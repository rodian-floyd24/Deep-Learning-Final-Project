"""Independent, outcome-blind checks of archived forecast documents, source clocks and chip tensors."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import requests
from PIL import Image

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent


def utc(value):
    return datetime.fromisoformat(value.replace('Z','+00:00')).astimezone(timezone.utc)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def audit():
    path=HERE/'contexts.csv'
    with path.open() as stream:
        contexts=list(csv.DictReader(stream))
    with (STUDY/'context_keys.csv').open() as stream:
        keys={r['context_id']:r for r in csv.DictReader(stream)}
    receipt=json.loads((HERE/'receipt.json').read_text())
    assert digest(path)==receipt['table_sha256'] and digest(HERE/'tensors.npz')==receipt['tensors_sha256']
    assert digest(STUDY/'context_keys.csv')==receipt['context_keys_sha256']
    assert len(keys)==len(contexts)==len({r['context_id'] for r in contexts})==receipt['total']
    by_day=defaultdict(list)
    docs={}
    for row in contexts:
        original=keys[row['context_id']]
        assert all(row[k]==v for k,v in original.items())
        assert bool(int(row['matched']))==(row['text_available']==row['radar_available']=='1')
        by_day[row['weather_day']].append(row)
        if row['text_available']=='1':
            docs[row['document_id']]=row
            assert row['office']!='KEY' and row['county_fips']!='12087' and int(row['words'])>=40
            wmo,body,anchor,cutoff=(utc(row[k]) for k in ('wmo_utc','body_utc','anchor_utc','intake_cutoff_utc'))
            assert anchor-timedelta(hours=24)<=max(wmo,body)==utc(row['issue_utc'])<=anchor<cutoff
            assert max(wmo,body)+timedelta(hours=1)==utc(row['text_available_by_utc'])<cutoff
            assert row['office'] in row['document_id']
    for name,row in docs.items():
        raw=STUDY/row['source_path']
        clean=STUDY/row['text_path']
        assert digest(raw)==row['raw_sha256'] and digest(clean)==row['text_sha256']
        archive=(STUDY/row['archive_query_path']).with_suffix('.gz')
        original=gzip.decompress(archive.read_bytes())
        assert hashlib.sha256(original).hexdigest()==json.loads((STUDY/row['archive_query_path']).read_text())['sha256']
        assert raw.read_bytes() in original.split(b'\x03')
    with np.load(HERE/'tensors.npz',allow_pickle=False) as loaded:
        ids=loaded['context_id'].tolist()
        tensors=loaded['radar']
    assert tensors.shape==(len(ids),2,128,128) and tensors.dtype==np.float32
    assert len(ids)==len(set(ids))==sum(r['radar_available']=='1' for r in contexts)
    assert len(docs)==receipt['distinct_originals']
    count=0
    for day,rows in sorted(by_day.items()):
        first=rows[0]
        office_ref=STUDY/first['office_lookup_path']
        jurisdiction_file=office_ref.with_name(office_ref.name.replace('.receipt.json','.json'))
        office_meta=json.loads(office_ref.read_text())
        assert digest(jurisdiction_file)==office_meta['sha256'] and day in office_meta['url']
        jurisdictions=defaultdict(set)
        for rec in json.loads(jurisdiction_file.read_text())['data']:
            if rec['ugc'].startswith('FLC'):
                jurisdictions['12'+rec['ugc'][3:]].add(rec['wfo'])
        png=HERE/'radar/source'/first['png_url'].split('/')[-1]
        wld=HERE/'radar/source'/first['wld_url'].split('/')[-1]
        for prefix,file in [('png',png),('wld',wld)]:
            if first[prefix+'_sha256']:
                assert digest(file)==first[prefix+'_sha256']
                rec=json.loads(file.with_suffix(file.suffix+'.json').read_text())
                assert rec['sha256']==first[prefix+'_sha256'] and rec['last_modified_utc']==first[prefix+'_last_modified_utc']
        for row in rows:
            if row['text_available']=='1':
                assert jurisdictions[row['county_fips']]=={row['office']}
            if not row['radar_available_by_proxy_utc']:continue
            available=max(utc(row[k]) for k in ('anchor_utc','png_last_modified_utc','wld_last_modified_utc'))+timedelta(hours=1)
            assert utc(row['radar_available_by_proxy_utc'])==available
            assert (available<utc(row['intake_cutoff_utc']))==(row['radar_available']=='1')
        active=[r for r in rows if r['radar_available']=='1']
        if not active:continue
        a,b,c,e,x0,y0=map(float,wld.read_text().split())
        assert a==.005 and e==-.005 and b==c==0
        with Image.open(png) as source:
            for r in active:
                row=int(np.floor((float(r['latitude'])-y0)/e+.5))-64
                col=int(np.floor((float(r['longitude'])-x0)/a+.5))-64
                assert (col,row)==(int(r['crop_left']),int(r['crop_top']))
                expected=np.asarray(source.crop((col,row,col+128,row+128)))
                chipfile=STUDY/r['radar_path']
                assert digest(chipfile)==r['chip_sha256']
                with Image.open(chipfile) as chip:
                    np.testing.assert_array_equal(np.asarray(chip),expected)
                k=int(r['tensor_row'])
                assert ids[k]==r['context_id']
                mask=expected!=0
                np.testing.assert_array_equal(tensors[k,1],mask)
                scaled=np.zeros((128,128),dtype=np.float32)
                scaled[mask]=(expected[mask].astype(np.float32)-1)/254
                np.testing.assert_array_equal(tensors[k,0],scaled)
                count+=1
    assert count==len(ids)==receipt['radar_available']
    result=dict(status='PASS',source_clock_days=len(by_day),raw_documents_rechecked=len(docs),
                source_pixel_recrops=count,exact_chip_tensor_matches=count,context_rows_reconciled=len(contexts),
                latest_anchor=max(by_day),source_table_sha256=digest(path))
    (HERE/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


def public_sample():
    # Fixed first document for each office/year, selected without claim outcomes.
    with (HERE/'contexts.csv').open() as stream:
        selected={}
        for r in sorted(csv.DictReader(stream),key=lambda x:(x.get('issue_utc',''),x['context_id'])):
            if r['text_available']=='1':
                selected.setdefault((r['office'],r['issue_utc'][:4]),r)
        stream.seek(0)
        for r in csv.DictReader(stream):
            if r['text_available']=='1' and r['wmo_utc']!=r['body_utc']:
                selected.setdefault(('clock-mismatch',r['document_id']),r)
    def compare(r):
        response=requests.get(r['source_url'],timeout=(12,45))
        clean=lambda b:b.replace(b'\r',b'').strip(b'\n\r\1\3 ')
        canonical=clean((STUDY/r['source_path']).read_bytes())
        matched=response.ok and clean(response.content)==canonical
        header_url_status=response.status_code
        if not matched and r['wmo_utc']!=r['body_utc']:
            alternate=utc(r['body_utc']).strftime('%Y%m%d%H%M')+'-'+r['document_id'].split('-',1)[1]
            response=requests.get(r['source_url'].rsplit('/',1)[0]+'/'+alternate,timeout=(12,45))
            matched=response.ok and clean(response.content)==canonical
        archive_receipt=json.loads((STUDY/r['archive_query_path']).read_text())
        if not matched:
            repeated=requests.get(archive_receipt['url'],timeout=(12,45))
            repeated.raise_for_status()
            assert hashlib.sha256(repeated.content).hexdigest()==archive_receipt['sha256']
            assert any(clean(block)==canonical for block in repeated.content.split(b'\x03'))
        return dict(document_id=r['document_id'],product_id_url=response.url,status=response.status_code,
                    header_url_status=header_url_status,
                    product_id_exact_match=matched,source_query_url=archive_receipt['url'],
                    fallback_bulk_query_verified=not matched,canonical_sha256=hashlib.sha256(canonical).hexdigest(),
                    retrieved_utc=datetime.now(timezone.utc).isoformat())
    with ThreadPoolExecutor(max_workers=3) as pool:
        docs={r['document_id']:r for r in selected.values()}
        checks=list(pool.map(compare,docs.values()))
    (HERE/'public_sample.json').write_text(json.dumps(checks,indent=2)+'\n')
    n=sum(r['product_id_exact_match'] for r in checks)
    print(f'{n}/{len(checks)} cross-checked by product ID; {len(checks)-n} confirmed by refetching their original bulk requests',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--public-sample',action='store_true')
    if p.parse_args().public_sample:
        public_sample()
    else:
        audit()
