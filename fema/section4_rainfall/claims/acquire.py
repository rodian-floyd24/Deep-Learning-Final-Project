"""Fetch the independent 2024 positive-payment claims cohort from FEMA with no outcome summaries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import time

import requests

HERE=Path(__file__).resolve().parent
BASE='https://www.fema.gov/api/open/v3/NfipClaims'
CATALOG='https://www.fema.gov/api/open/v1/OpenFemaDataSets'
ALL="state eq 'FL' and yearOfLoss eq 2024"
POS=ALL+" and amountPaidOnBuildingClaim gt 0"
FEATURES=['id','state','yearOfLoss','dateOfLoss','openDate','asOfDate','countyCode','occupancyType','totalBuildingInsuranceCoverage','originalConstructionDate','ratedFloodZone','numberOfFloorsInTheInsuredBuilding','elevatedBuildingIndicator','basementEnclosureCrawlspaceType','postFIRMConstructionIndicator','policyCount','condominiumCoverageTypeCode','eventDesignationNumber','ficoNumber']
TOP=5000


def now(): return datetime.now(timezone.utc).isoformat()
def digest_bytes(b): return hashlib.sha256(b).hexdigest()
def read_json(path): return json.loads(path.read_text())
def write_json(p,v):
    tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(v,indent=2)+'\n')
    tmp.replace(p)

def fetch(url,params):
    for i in range(5):
        try:
            r=requests.get(url,params=params,timeout=(15,100),headers={'User-Agent':'NFIP-academic-research/1.0 (public anonymous data)'})
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i==4:raise
            time.sleep(2**i)

def compact_count(query):
    r=fetch(BASE,{'$filter':query,'$select':'id,asOfDate','$top':1,'$orderby':'id asc','$inlinecount':'allpages'})
    j=r.json()
    return dict(count=int(j['metadata']['count']),as_of=j['NfipClaims'][0]['asOfDate'],url=r.url)

def signature():
    j=fetch(CATALOG,{'$filter':"name eq 'NfipClaims'"}).json()
    rows=[x for x in j['OpenFemaDataSets'] if int(x['version'])==3]
    if len(rows)!=1:raise ValueError('OpenFEMA v3 catalog entry unavailable')
    return {k:rows[0].get(k) for k in ['name','version','recordCount','lastDataSetRefresh','hash']}

def download(kind,count,sig):
    folder=HERE/('withheld/pages' if kind=='target' else 'source/pages')
    folder.mkdir(parents=True,exist_ok=True)
    cols=['id','amountPaidOnBuildingClaim'] if kind=='target' else FEATURES
    def page(skip):
        name=f'{kind}_{skip:06d}.json.gz'
        path=folder/name
        if path.is_file():
            b=gzip.decompress(path.read_bytes())
        else:
            query={'$filter':POS,'$orderby':'id asc','$select':','.join(cols),'$skip':skip,'$top':TOP}
            r=fetch(BASE,query)
            b=r.content
            tmp=path.with_suffix('.partial')
            tmp.write_bytes(gzip.compress(b,mtime=0))
            tmp.replace(path)
        j=json.loads(b)
        rows=j['NfipClaims']; ids=[r['id'] for r in rows]
        if len(ids)!=min(TOP,count-skip) or ids!=sorted(set(ids)) or j['metadata']['version']!='v3' or j['metadata']['filter']!=POS:
            raise ValueError(f'Invalid {kind} page {skip}')
        if not all(set(x)==set(cols) for x in rows): raise ValueError('Projection changed')
        if kind=='features' and len(set(r['asOfDate'] for r in rows))!=1:raise ValueError('Mixed claims snapshots')
        return dict(file=str(path.relative_to(HERE)),count=len(ids),first_id=ids[0],last_id=ids[-1],sha256=digest_bytes(path.read_bytes()),query_utc=j['metadata']['rundate'],url=j['metadata']['url'])
    with ThreadPoolExecutor(max_workers=4) as threads: pages=list(threads.map(page,range(0,count,TOP)))
    if any(b['first_id']<=a['last_id'] for a,b in zip(pages,pages[1:])):raise ValueError('Nonunique or disordered page boundaries')
    return pages

def main():
    manifest=HERE/'source/manifest.json';manifest.parent.mkdir(parents=True,exist_ok=True)
    started=now();sig=signature();all_start=compact_count(ALL);pos_start=compact_count(POS)
    active=HERE/'source/checkpoint.json'
    identity=dict(signature=sig,all_n=all_start['count'],positive_n=pos_start['count'],as_of=pos_start['as_of'])
    if active.exists() and read_json(active)!=identity: raise ValueError('Snapshot changed; use fresh cache directory')
    write_json(active,identity)
    print('Stable-snapshot source check:',identity,flush=True)
    f=download('features',pos_start['count'],sig)
    t=download('target',pos_start['count'],sig)
    if signature()!=sig or all_start!=compact_count(ALL) or pos_start!=compact_count(POS):raise ValueError('Snapshot changed during acquisition')
    if [(x['first_id'],x['last_id'],x['count']) for x in f]!=[(x['first_id'],x['last_id'],x['count']) for x in t]: raise ValueError('Feature and target ranges differ')
    write_json(manifest,dict(started_utc=started,completed_utc=now(),source=BASE,filter=POS,sort='id asc',catalog=CATALOG,**identity,features=FEATURES,feature_pages=f,withheld_target_pages=t))
    print('Fetched all positive-payment feature and sealed target pages',flush=True)

if __name__=='__main__':main()
