"""Retrieve and audit the 2024 FEMA floodEvent projection. No payment values are requested."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gzip
import json
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT))
from section4_rainfall.claims import acquire


def main():
    old=acquire.read_json(PROJECT/'section4_rainfall/claims/source/manifest.json')
    assert acquire.signature()==old['signature']
    folder=HERE/'event_pages'
    folder.mkdir(exist_ok=True)
    cols=['id','asOfDate','floodEvent','eventDesignationNumber','ficoNumber']
    def get(item):
        i,original=item
        path=folder/f'events_{i:03}.json.gz'
        if not path.exists():
            response=acquire.fetch(acquire.BASE,{'$filter':old['filter'],'$orderby':'id asc','$select':','.join(cols),'$skip':i*acquire.TOP,'$top':acquire.TOP})
            data=response.content
            tmp=path.with_suffix('.partial')
            tmp.write_bytes(gzip.compress(data,mtime=0));tmp.replace(path)
        raw=path.read_bytes(); page=json.loads(gzip.decompress(raw))
        rows=page['NfipClaims']; ids=[x['id'] for x in rows]
        assert ids==sorted(set(ids)) and [len(rows),ids[0],ids[-1]]==[original['count'],original['first_id'],original['last_id']]
        assert page['metadata']['filter']==old['filter'] and all(set(x)==set(cols) and x['asOfDate']==old['as_of'] for x in rows)
        with gzip.open(PROJECT/'section4_rainfall/claims'/original['file'],'rt') as fd:
            source=json.load(fd)['NfipClaims']
        assert ids==[x['id'] for x in source]
        return dict(file=str(path.relative_to(HERE)),sha256=acquire.digest_bytes(raw),rows=len(rows),url=page['metadata']['url'],query_utc=page['metadata']['rundate'])
    with ThreadPoolExecutor(max_workers=4) as workers:
        results=list(workers.map(get,enumerate(old['feature_pages'])))
    assert acquire.signature()==old['signature']
    acquire.write_json(HERE/'events_2024_source.json',dict(source=acquire.BASE,signature=old['signature'],projection=cols,filter=old['filter'],cohort_asof=old['as_of'],retrieved_utc=acquire.now(),pages=results))
    print(sum(x['rows'] for x in results),'outcome-free event rows')
if __name__=='__main__':main()
