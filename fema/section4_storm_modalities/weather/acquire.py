"""Acquire as-issued land discussions and NEXRAD reflectivity by Florida county and date."""
import argparse
import csv
import gzip
import importlib.util
import json
import re
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
from PIL import Image

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PILOT = STUDY.parent / "section4_multimodal"
UTC = timezone.utc


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


radar = load_module("pilot_radar", HERE / "pilot_helpers/radar.py")
land = load_module("pilot_land", HERE / "pilot_helpers/land.py")
radar.ROOT = HERE / "radar"
radar.STUDY = STUDY
sha = land.sha
iso = land.iso
as_time = radar.as_time
GEO_SERVICE = "https://mesonet.agron.iastate.edu/api/1/nws/ugcs.json"
WMO = re.compile(r'^((?:FXUS|FXCA)\d{2})[ \t]+(K[A-Z]{3})[ \t]+(\d{2})(\d{2})(\d{2})(?:[ \t]+([A-Z]{3}))?[ \t]*$', re.M)
PRINT_TIME = re.compile(r'^\s*(\d{1,2}):?(\d{2})\s*(AM|PM)\s*(EST|EDT|CST|CDT)\s+(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+(\w{3})\s+(\d{1,2}),?\s+(\d{4})\b', re.I | re.M)


def load_keys(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows and len(rows) == len({r["context_id"] for r in rows})
    for row in rows:
        ts = as_time(row["anchor_utc"])
        assert ts.year <= 2024 and ts.hour == 18 and as_time(row["intake_cutoff_utc"]) - ts == timedelta(hours=6)
        assert row["county_fips"].startswith("12") and row["context_id"]==row["county_fips"]+"_"+ts.strftime("%Y%m%d")
    return rows


def use_pilot(file, previous):
    if not file.exists() and previous.is_file():
        shutil.copyfile(previous, file)


def get(url, params=None):
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, timeout=(12,50))
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(1+2*attempt)


def archived_offices(ts):
    path = HERE / "geo" / f"ugc_{ts:%Y%m%d}.json"
    note = path.with_suffix(".receipt.json")
    if path.exists() and note.exists():
        raw = path.read_bytes()
        assert sha(raw)==json.loads(note.read_text())["sha256"]
    else:
        resp = get(GEO_SERVICE, {"state":"FL", "valid":iso(ts)})
        raw = resp.content
        assert "data" in resp.json()
        path.write_bytes(raw)
        radar.put_json(note, dict(url=resp.url, sha256=sha(raw), retrieved_utc=iso(datetime.now(UTC))))
    offices = defaultdict(set)
    for rec in json.loads(raw)["data"]:
        if re.fullmatch("FLC[0-9]{3}",rec["ugc"]):
            offices["12"+rec["ugc"][3:]].update(re.findall(r"\b[A-Z]{3}\b",rec["wfo"] or ""))
    # NWS issues separate land products for mainland Monroe (Miami) and the Florida Keys (Key West).
    # A county-only NFIP input cannot identify which office issued the local narrative.
    offices["12087"]={"MFL","KEY"}
    return offices


def radar_records(ts):
    stem=radar.BASE+ts.strftime('%Y/%m/%d/GIS/uscomp/n0q_%Y%m%d%H%M.')
    recs=[]
    for ext in ('png','wld'):
        url=stem+ext
        basename=url.rsplit("/",1)[1]
        for name in (basename,basename+'.json'):
            use_pilot(HERE/'radar/source'/name,PILOT/'images/source'/name)
        recs.append(radar.cache_source(url))
    return recs


def archive_text(ts, office):
    stem=f'AFD{office}-{ts:%Y%m%dT%H%MZ}.txt'
    path=HERE/'text/archives'/(stem+'.gz')
    note=HERE/'text/archives'/(stem+'.json')
    for f in (path,note):
        use_pilot(f,PILOT/'text/archives'/f.name)
    if path.exists() and note.exists():
        raw=gzip.decompress(path.read_bytes())
        assert sha(raw)==json.loads(note.read_text())['sha256']
        return raw
    params=dict(pil='AFD'+office,sdate=(ts-timedelta(hours=25)).strftime('%Y-%m-%dT%H:%MZ'),
                edate=(ts+timedelta(minutes=1)).strftime('%Y-%m-%dT%H:%MZ'),limit=100,order='asc',fmt='text')
    resp=get(land.SERVICE,params)
    raw=resp.content
    assert b'<html' not in raw[:250].lower() and raw.count(b'\x03')<100
    path.write_bytes(gzip.compress(raw,compresslevel=6,mtime=0))
    radar.put_json(note,dict(url=resp.url,sha256=sha(raw),bytes=len(raw),retrieved_utc=iso(datetime.now(UTC))))
    return raw


def progress_map(func, jobs, name, workers):
    result={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(func,*key if isinstance(key,tuple) else (key,)):key for key in jobs}
        for i, future in enumerate(as_completed(futures),1):
            key=futures[future]
            result[key]=future.result()
            if i%50==0 or i==len(futures):
                print(f"{name}: {i}/{len(futures)}",flush=True)
    return result


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--keys',type=Path,default=STUDY/'context_keys.csv')
    args.add_argument('--stage',choices=['radar','text','pack'],required=True)
    opt=args.parse_args()
    for folder in ['geo','radar/source','radar/chips','text/archives','text/raw','text/clean']:
        (HERE/folder).mkdir(parents=True,exist_ok=True)
    rows=load_keys(opt.keys)
    bytime=defaultdict(list)
    for row in rows:bytime[as_time(row['anchor_utc'])].append(row)
    if opt.stage=='radar':
        progress_map(radar_records,sorted(bytime),'radar',4)
    elif opt.stage=='text':
        offices=progress_map(archived_offices,sorted(bytime),'jurisdictions',6)
        queries={(ts,next(iter(offices[ts][r['county_fips']]))) for ts,group in bytime.items() for r in group if len(offices[ts][r['county_fips']])==1}
        progress_map(archive_text,sorted(queries),'AFD',6)
    else:
        pack(rows,bytime,opt.keys)


def parse_original(block, office, extract=True):
    raw=block.decode('ascii', errors='replace').replace('\r','')
    w=WMO.search(raw[:250])
    printed=PRINT_TIME.search(raw[:700])
    if not w or w[2]!='K'+office or w[6] or not printed or not re.search(r'^AFD'+office+r'[ \t]*$',raw[:260],re.M):
        return None
    if re.search(r'\b(?:CORRECT(?:ED|ION)|RESENT|RETRANSMISSION)\b',raw[:printed.end()],re.I):
        return None
    hour,minute,ap,zone,month,day,year=printed.groups()
    fixed={'EDT':-4,'EST':-5,'CDT':-5,'CST':-6}[zone.upper()]
    if not(1<=int(hour)<=12 and 0<=int(minute)<60 and 0<=int(w[4])<24 and 0<=int(w[5])<60):
        return None
    body=datetime.strptime(f'{month} {day} {year}','%b %d %Y').replace(
        hour=int(hour)%12+(12 if ap.upper()=='PM' else 0),minute=int(minute),tzinfo=timezone(timedelta(hours=fixed))).astimezone(UTC)
    days=[body+timedelta(days=k) for k in (-1,0,1) if (body+timedelta(days=k)).day==int(w[3])]
    if len(days)!=1:return None
    wmo=days[0].replace(hour=int(w[4]),minute=int(w[5]),second=0,microsecond=0)
    if abs((wmo-body).total_seconds())>3600:return None
    if not extract:
        return dict(issue=max(wmo,body),raw=block)
    # Some offices add bracketed period qualifiers to standard headings.
    lines=[]
    for line in raw[printed.end():].splitlines():
        if re.match(r'^\.[A-Za-z]',line):
            line=re.sub(r'\s*\[[^\]\n]+\](?=\.{2,})','',line)
        if not re.match(r'^\s*Issued at\s+\d',line, re.I):
            lines.append(line)
    narrative=land.land_text(lines)
    words=len(land.WORDS.findall(narrative))
    if words<40:return None
    stem=f'{wmo:%Y%m%d%H%M}-{w[2]}-{w[1]}-AFD{office}'
    return dict(document_id=stem,wmo=wmo,body=body,issue=max(wmo,body),words=words,narrative=narrative,raw=block,raw_hash=sha(block))


def text_match(ts,office):
    candidates=[d for block in archive_text(ts,office).split(b'\x03') if (d:=parse_original(block,office,extract=False))]
    cutoff=ts+timedelta(hours=6)
    candidates=[d for d in candidates if ts-timedelta(hours=24)<=d['issue']<=ts and d['issue']+timedelta(hours=1)<cutoff]
    best={}
    for issue in sorted({d['issue'] for d in candidates},reverse=True):
        best={original['raw_hash']:original for d in candidates if d['issue']==issue
              and (original:=parse_original(d['raw'],office))}
        if best:break
    if not best:return dict(text_available=0,text_reason='no_eligible_land_discussion',office=office)
    if len(best)!=1:return dict(text_available=0,text_reason='ambiguous_simultaneous_originals',office=office)
    d=next(iter(best.values()))
    stem=d['document_id']
    result=dict(text_available=1,text_reason='ok',office=office,document_id=stem,wmo_utc=iso(d['wmo']),
                body_utc=iso(d['body']),issue_utc=iso(d['issue']),text_available_by_utc=iso(d['issue']+timedelta(hours=1)),
                words=d['words'],source_url='https://mesonet.agron.iastate.edu/api/1/nwstext/'+stem,
                archive_query_path=f'weather/text/archives/AFD{office}-{ts:%Y%m%dT%H%MZ}.txt.json')
    for folder,content,pathkey,hashkey in [('raw',d['raw'],'source_path','raw_sha256'),('clean',d['narrative'].encode(),'text_path','text_sha256')]:
        path=HERE/'text'/folder/(stem+'.txt')
        if path.exists() and path.read_bytes()!=content:
            raise ValueError(f'Conflicting selected document {stem}')
        path.write_bytes(content)
        result[pathkey]=path.relative_to(STUDY).as_posix()
        result[hashkey]=sha(content)
    return result


def pack(rows,bytime,keys):
    ids=[]
    indexes=[]
    tensor_path=HERE/'staging.npy'
    tensors=np.lib.format.open_memmap(tensor_path,mode='w+',dtype=np.float32,shape=(len(rows),2,128,128))
    for i,ts in enumerate(sorted(bytime),1):
        offices=archived_offices(ts)
        text_hits={}
        recs=radar_records(ts)
        usable=(all(not rec.get('missing') and rec.get('last_modified_utc') for rec in recs) and
                max(ts,*(as_time(rec['last_modified_utc']) for rec in recs))+timedelta(hours=1)<ts+timedelta(hours=6))
        img=None
        matrix=None
        if usable:
            base=HERE/'radar/source'/ts.strftime('n0q_%Y%m%d%H%M')
            img=Image.open(base.with_suffix('.png'))
            if img.mode!='P' or img.size not in ((12000,5200),(12200,5400)):
                raise ValueError(f'Unexpected grid for {ts}: {img.mode}, {img.size}')
            matrix=[float(k) for k in base.with_suffix('.wld').read_text().split()]
        try:
            for row in bytime[ts]:
                county=row['county_fips']
                candidates=offices[county]
                if len(candidates)==1:
                    office=next(iter(candidates))
                    if office not in text_hits:text_hits[office]=text_match(ts,office)
                    match=text_hits[office]
                else:
                    match=dict(text_available=0,text_reason='ambiguous_county_office' if candidates else 'no_county_office',
                               office='|'.join(sorted(candidates)))
                radar_info,tensor=radar.extract_one(row,recs,img,matrix)
                radar_ok=int(tensor is not None)
                radar_info.pop('admitted')
                radar_info.pop('embedded_tensor_row',None)
                idx=dict(row,**match)
                idx.update({k:v for k,v in radar_info.items() if k not in row})
                idx['radar_available']=radar_ok
                idx['radar_reason']=idx.pop('status')
                idx['radar_available_by_proxy_utc']=idx.pop('available_by_proxy_utc',None)
                idx['office_lookup_path']=f'weather/geo/ugc_{ts:%Y%m%d}.receipt.json'
                idx['matched']=int(bool(radar_ok and match['text_available']))
                idx['status']='ok' if idx['matched'] else '|'.join(k for k in [idx['text_reason'],idx['radar_reason']] if k!='ok')
                if radar_ok:
                    idx['tensor_row']=len(ids)
                    ids.append(row['context_id'])
                    tensors[idx['tensor_row']]=tensor
                indexes.append(idx)
        finally:
            if img is not None:img.close()
        if i%25==0: print(f'Packed {i}/{len(bytime)} dates',flush=True)
    assert ids and len(ids)==len(set(ids)) and len(indexes)==len(rows)
    np.savez_compressed(HERE/'tensors.tmp.npz',context_id=np.asarray(ids),radar=tensors[:len(ids)])
    (HERE/'tensors.tmp.npz').replace(HERE/'tensors.npz')
    del tensors
    tensor_path.unlink()
    fields=list(dict.fromkeys(key for row in indexes for key in row))
    with (HERE/'contexts.tmp.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(indexes)
    (HERE/'contexts.tmp.csv').replace(HERE/'contexts.csv')
    receipt=dict(context_keys_sha256=sha(keys.read_bytes()), total=len(rows), distinct_dates=len(bytime),
        matched=sum(r['matched'] for r in indexes), text_available=sum(r['text_available'] for r in indexes),
        radar_available=len(ids),text_reasons=dict(Counter(r['text_reason'] for r in indexes)),
        radar_reasons=dict(Counter(r['radar_reason'] for r in indexes)), distinct_originals=len({r['document_id'] for r in indexes if r['text_available']}),
        offices=sorted({r['office'] for r in indexes if r['text_available']}),
        matched_by_split=dict(Counter(r['split'] for r in indexes if r['matched'])),
        shape=[len(ids),2,128,128], dtype='float32',table_sha256=sha((HERE/'contexts.csv').read_bytes()),
        tensors_sha256=sha((HERE/'tensors.npz').read_bytes()),timing='18:00 UTC anchor, six hours before conservative cutoff. Latest uncoded original AFD in preceding 24h by later of WMO header and printed issue; issue + 1h strictly before cutoff. National PNG and world file Last-Modified and nominal time (latest of three) + 1h strictly before cutoff. Historical timestamps and buffer proxy public availability, not carrier intake logs.',
        jurisdictions='Per-anchor archived NWS county UGC crosswalk via IEM (state=FL and valid=UTC anchor). Monroe excluded from text because separate NWS Miami mainland and NWS Key West island forecast zones share one NFIP county FIPS.',
        ugc_documentation='https://mesonet.agron.iastate.edu/api/1/docs#/nws/service_nws_ugcs__fmt__get', text_service=land.SERVICE,
        radar_documentation='https://mesonet.agron.iastate.edu/docs/nexrad_mosaic/',lookup='https://mesonet.agron.iastate.edu/GIS/rasters.php?rid=2',
        radar_product='IEM national N0Q base-reflectivity mosaic from Level III. N0B input after April 18 2022; same archive product and encoded dBZ mapping, with changing source resolution. Before September 7 2016 radar values were quantized to integer dBZ. Earlier domain expanded August 8 2014; crop uses daily world file.',
        radar_channels='128x128 native 0.005-degree EPSG:4326 pixels centered at fixed county coordinate (zero-based center [64,64]); dBZ=(index-65)/2 for index>0. First channel (index-1)/254 on observed indices; second binary indicates positive encoded index. Zero is missing/no encoded echo, and not proof of no rain.')
    radar.put_json(HERE/'receipt.json',receipt)
    print({k:receipt[k] for k in ('total','matched','text_available','radar_available','matched_by_split','text_reasons','radar_reasons')},flush=True)


if __name__=='__main__':
    main()
