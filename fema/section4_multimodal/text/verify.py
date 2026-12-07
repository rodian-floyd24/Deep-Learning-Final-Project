"""Verify all mapped text against raw issue lines, release cutoffs and optional independent archive endpoint."""
import argparse
import csv
import hashlib
import json
import re
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path

import requests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def utc(s):
    return datetime.fromisoformat(s.replace('Z','+00:00'))

def digest(b):
    return hashlib.sha256(b).hexdigest()

def canonical(b):
    return b.replace(b'\r',b'').strip(b'\n\r\1\3 ')

def public_copy(item):
    name, r=item
    body=(ROOT/r['source_path']).read_bytes()
    for retry in range(4):
        try:
            response=requests.get(r['source_url'],timeout=30)
            response.raise_for_status()
            assert canonical(response.content)==canonical(body), (name, 'original differs across archive products')
            return name, digest(canonical(body))
        except requests.RequestException:
            if retry==3:raise
            time.sleep(1+retry)

def run(independent):
    table=HERE/'context_text.csv'; receipt=json.loads((HERE/'receipt.json').read_text())
    keys={r['context_id']:r for r in csv.DictReader((ROOT/'context_keys.csv').open())}
    rows=list(csv.DictReader(table.open()))
    documents={r['document_id']:r for r in rows if r['text_available']=='1'}
    assert digest(table.read_bytes())==receipt['table_sha256']
    assert len(rows)==len(keys)==len(set(r['context_id'] for r in rows))
    assert {r['context_id'] for r in rows}==set(keys)
    assert all(r['text_available']=='1' for r in rows)
    for r in rows:
        k=keys[r['context_id']]
        assert k['split']==r['split'] and k['anchor_utc']==r['anchor_utc'] and k['intake_cutoff_utc']==r['intake_cutoff_utc']
        b=(ROOT/r['source_path']).read_bytes(); c=(ROOT/r['text_path']).read_bytes()
        assert digest(b)==r['raw_sha256'] and digest(c)==r['text_sha256']
        raw=b.decode('ascii','replace')
        wmo=re.search(r'FXUS62 KTBW (\d{6})\s*\nAFDTBW\b',raw).group(1)
        ref=datetime.strptime(r['document_id'][:12],'%Y%m%d%H%M').replace(tzinfo=timezone.utc)
        assert wmo==ref.strftime('%d%H%M') and ref==utc(r['wmo_utc'])
        line=re.search(r'^\s*(\d{1,2}):?(\d{2})\s*([AP]M)\s+(EDT|EST)\s+\w+\s+(\w+)\s+(\d+),?\s+(\d{4})\s*$',raw[:650],re.I|re.M)
        h,m,ap,zone,mo,d,y=line.groups()
        local=datetime.strptime(f'{y} {mo} {d} {h}:{m} {ap}', '%Y %b %d %I:%M %p')
        refbody=local.replace(tzinfo=timezone.utc)+timedelta(hours={'EDT':4,'EST':5}[zone.upper()])
        latest=max(ref,refbody)
        assert refbody==utc(r['body_utc']) and latest==utc(r['issue_utc'])
        assert utc(r['anchor_utc'])-timedelta(hours=24)<=latest<=utc(r['anchor_utc'])
        assert latest+timedelta(hours=1)==utc(r['available_by_utc'])<utc(r['intake_cutoff_utc'])
        assert int(r['words'])>=40
    train={r['document_id'] for r in rows if r['split']=='train'}
    val={r['document_id'] for r in rows if r['split']!='train'}
    assert not train&val
    cache=HERE/'archive_crosscheck.json'
    if independent:
        with ThreadPoolExecutor(max_workers=3) as pool:
            proofs=dict(pool.map(public_copy,documents.items()))
        cache.write_text(json.dumps(proofs,indent=2,sort_keys=True)+'\n')
    if cache.exists():
        proofs=json.loads(cache.read_text())
        assert set(proofs)==set(documents)
        assert all(digest(canonical((ROOT/r['source_path']).read_bytes()))==proofs[k] for k,r in documents.items())
    words=[int(r['words']) for r in documents.values()]
    summary=dict(status='PASS',contexts=len(rows),unique_documents=len(documents),
                 distinct_documents_by_split={'train':len(train),'validation':len(val)},
                 words_min_median_max=[min(words),statistics.median(words),max(words)],
                 by_split=dict(Counter(r['split'] for r in rows)),
                 official_two_clock_checks=len(documents),
                 independent_archive_endpoint_verified=len(documents) if cache.exists() else 0,
                 shortest_buffer_to_cutoff_hours=min((utc(r['intake_cutoff_utc'])-utc(r['available_by_utc'])).total_seconds()/3600 for r in rows),
                 context_text_sha256=digest(table.read_bytes()))
    (HERE/'audit.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify-public-copy',action='store_true')
    run(p.parse_args().verify_public_copy)
