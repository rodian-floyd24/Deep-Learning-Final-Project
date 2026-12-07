"""Fetch and crop IEM 8-bit NEXRAD base reflectivity for prespecified county-times."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
import csv
import hashlib
import json
import time

from PIL import Image
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
SIDE = 128
BASE = 'https://mesonet.agron.iastate.edu/archive/data/'
RETRIEVAL_TIMEOUT = (12, 75)


def sha(content):
    return hashlib.sha256(content).hexdigest()


def put_json(path, doc):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def as_time(text):
    return datetime.fromisoformat(text.replace('Z', '+00:00')).astimezone(timezone.utc)


def cache_source(url):
    folder = ROOT / 'source'
    path = folder / url.rsplit('/', 1)[1]
    note = folder / (path.name + '.json')
    if path.exists() and note.exists():
        rec = json.loads(note.read_text())
        if rec['url'] == url and rec['sha256'] == sha(path.read_bytes()):
            return rec
        raise ValueError(f'Archive integrity failed for {path.name}')
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=RETRIEVAL_TIMEOUT)
            if response.status_code in (404, 410):
                return dict(url=url, status=response.status_code, missing=True)
            response.raise_for_status()
            body = response.content
            if path.suffix == '.png' and not body.startswith(b'\x89PNG\r\n\x1a\n'):
                raise ValueError('Archive returned a non-PNG response')
            mod = response.headers.get('Last-Modified')
            rec = dict(url=url, final_url=response.url, status=response.status_code, bytes=len(body),
                       sha256=sha(body), retrieved_utc=datetime.now(timezone.utc).isoformat(),
                       last_modified_utc=parsedate_to_datetime(mod).astimezone(timezone.utc).isoformat() if mod else None)
            path.write_bytes(body)
            put_json(note, rec)
            return rec
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def channels(index):
    # IEM's LUT: zero = missing, one = -32 dBZ, 65 = 0 dBZ, 255 = 95 dBZ.
    signal = index > 0
    scaled = np.where(signal, (index.astype(np.float32)-1)/254, 0.)
    return np.stack((scaled,signal.astype(np.float32)))


def extract_one(row, records, image, transform):
    ts = as_time(row['anchor_utc'])
    cutoff = as_time(row['intake_cutoff_utc'])
    assert (cutoff-ts) == timedelta(hours=6) and ts.hour == 18 and ts.minute == 0
    common = dict(context_id=row['context_id'], split=row['split'], county_fips=row['county_fips'],
                  weather_day=ts.date().isoformat(), anchor_utc=ts.isoformat(),
                  intake_cutoff_utc=cutoff.isoformat(), radar_path='', admitted=False)
    refs = {'png':records[0], 'wld':records[1]}
    for key, rec in refs.items():
        for field in ('url','sha256','last_modified_utc'):
            common[f'{key}_{field}'] = rec.get(field)
    if any(v.get('missing') for v in refs.values()):
        return dict(common,status='source_missing'),None
    if not all(v['last_modified_utc'] for v in refs.values()):
        return dict(common,status='mtime_missing'),None
    available = max(ts, *(as_time(v['last_modified_utc']) for v in refs.values())) + timedelta(hours=1)
    common['available_by_proxy_utc'] = available.isoformat()
    if available >= cutoff:
        return dict(common,status='mtime_plus_buffer_failed'),None
    dx, col_rot, row_rot, dy, lon0, lat0 = transform
    assert col_rot==row_rot==0 and dx==.005 and dy==-.005
    lon, lat = float(row['longitude']), float(row['latitude'])
    col, pixrow = int(np.floor((lon-lon0)/dx+.5)), int(np.floor((lat-lat0)/dy+.5))
    left, top = col - SIDE//2, pixrow - SIDE//2
    bounds = (left,top,left+SIDE,top+SIDE)
    assert left>=0 and top>=0 and bounds[2]<=image.width and bounds[3]<=image.height
    assert np.isclose(lon,lon0+col*dx,atol=abs(dx)/2,rtol=0)
    assert np.isclose(lat,lat0+pixrow*dy,atol=abs(dy)/2,rtol=0)
    path = ROOT / 'chips' / f"{row['context_id']}.png"
    crop = image.crop(bounds)
    crop.save(path, optimize=True)
    ix = np.asarray(crop)
    tensor = channels(ix)
    with Image.open(path) as recorded:
        assert recorded.mode=='P'
        np.testing.assert_array_equal(ix,np.asarray(recorded))
    present = ix[ix>0]
    peak = (float(present.max())-65)/2 if present.size else None
    assert tuple(ix.shape)==(SIDE,SIDE) and np.isfinite(tensor).all()
    common.update(status='ok',admitted=True,radar_path=path.relative_to(STUDY).as_posix(),chip_sha256=sha(path.read_bytes()),
                  crop_left=left,crop_top=top,crop_width=SIDE,crop_height=SIDE,
                  pixel_width_degrees=dx,pixel_height_degrees=dy,source_width=image.width,source_height=image.height,
                  county_longitude=lon,county_latitude=lat,
                  first_pixel_center_lon=lon0+left*dx,first_pixel_center_lat=lat0+top*dy,
                  last_pixel_center_lon=lon0+(left+SIDE-1)*dx,last_pixel_center_lat=lat0+(top+SIDE-1)*dy,
                  encoded_fraction=float((ix>0).mean()),peak_dbz=peak,embedded_tensor_row=None)
    return common,tensor


def main():
    keypath = STUDY/'context_keys.csv'
    with keypath.open() as stream:
        keys = list(csv.DictReader(stream))
    assert keys and len({r['context_id'] for r in keys})==len(keys)
    assert all(r['split'] in ('train','validation') for r in keys)
    for name in ('source','chips'):
        (ROOT/name).mkdir(exist_ok=True)
    bytime = {}
    for r in keys:
        ts=as_time(r['anchor_utc'])
        bytime.setdefault(ts,[]).append(r)
    def urls(ts):
        stem=BASE+ts.strftime('%Y/%m/%d/GIS/uscomp/n0q_%Y%m%d%H%M.')
        return [stem+ext for ext in ['png','wld']]
    allurls=[url for ts in sorted(bytime) for url in urls(ts)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        fetched=dict(zip(allurls,pool.map(cache_source,allurls),strict=True))
    items={}
    for ts,ctx in bytime.items():
        records=[fetched[u] for u in urls(ts)]
        name=ts.strftime('n0q_%Y%m%d%H%M')
        if any(r.get('missing') for r in records):
            for r in ctx:items[r['context_id']]=extract_one(r,records,None,None)
            continue
        matrix=list(map(float,(ROOT/'source'/(name+'.wld')).read_text().split()))
        with Image.open(ROOT/'source'/(name+'.png')) as img:
            assert img.mode=='P' and img.size==(12200,5400)
            for r in ctx:items[r['context_id']]=extract_one(r,records,img,matrix)
    rows=[];data=[];ids=[]
    for r in keys:
        note,tensor=items[r['context_id']]
        if tensor is not None:
            note['embedded_tensor_row']=len(data)
            ids.append(r['context_id'])
            data.append(tensor)
        rows.append(note)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (ROOT/'index.csv').open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=fields)
        out.writeheader()
        out.writerows(rows)
    assert data, 'No radar rasters cleared timing and geometry checks'
    np.savez_compressed(ROOT/'tensors.npz',context_id=np.asarray(ids),radar=np.stack(data))
    receipt=dict(total=len(rows),admitted=len(ids),source_times=len(bytime),shape=list(np.stack(data).shape),
                 dtype='float32',context_keys_sha256=sha(keypath.read_bytes()),
                 index_sha256=sha((ROOT/'index.csv').read_bytes()),tensors_sha256=sha((ROOT/'tensors.npz').read_bytes()),
                 admitted_by_split={s:sum(r['admitted'] and r['split']==s for r in rows) for s in ('train','validation')},
                 source_urls=allurls,edge='128 native 0.005 degree pixels per side; center pixel row/col 64 (zero indexed)',
                 cutoff='max(nominal time, PNG HTTP Last-Modified, world file HTTP Last-Modified) plus 1 hour, strictly before context cutoff',
                 zero_index='Index 0 is no encoded echo or unavailable. It does not confirm no precipitation or sensor coverage.',
                 crs='EPSG:4326',source_documentation='https://mesonet.agron.iastate.edu/docs/nexrad_mosaic/',
                 lookup='https://mesonet.agron.iastate.edu/GIS/rasters.php?rid=2',
                 rights='https://mesonet.agron.iastate.edu/disclaimer.php')
    put_json(ROOT/'receipt.json',receipt)
    print({k:receipt[k] for k in ('total','admitted','source_times','shape','admitted_by_split')})

if __name__=='__main__':
    main()
