"""Cache complete original NWS bulletin text, including multiple issuances per day."""
import concurrent.futures
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import time

import requests

HERE=Path(__file__).resolve().parent
CACHE=HERE/'source'/'bulletins'
CACHE.mkdir(exist_ok=True)
SITES='AAF APF DAB EYW FLL FMY GNV JAX MCO MIA MLB PBI PNS SRQ TLH TPA VRB'.split()
SPAN=[(y, y+2) for y in range(2000,2022,2)] + [(2023,2026)]
URL='https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py'

def fetch(job):
    station,(start,end)=job
    prefix=CACHE/f'{station}_{start}_{end}'
    record=prefix.with_suffix('.json'); archive=prefix.with_suffix('.txt.gz')
    if record.is_file() and archive.is_file():
        return json.loads(record.read_text())
    query=dict(pil='CLI'+station,sdate=f'{start}-01-01T00:00Z',edate=f'{end}-01-01T00:00Z',limit=9999,fmt='text',order='asc')
    for attempt in range(5):
        try:
            r=requests.get(URL,params=query,timeout=(20,150),headers={'User-Agent':'NFIP university research; historical daily CLI verification'})
            r.raise_for_status();data=r.content
            empty=data.strip()==('ERROR: Could not Find: CLI'+station).encode()
            if not empty and (b'ERROR' in data[:120] or b'<html' in data[:200].lower() or not data.lstrip().startswith(b'\x01')):
                raise ValueError(f'Unexpected reply {data[:120]!r}')
            count=data.count(b'\x03')
            if count>=9999 or (len(data)>300 and count==0): raise ValueError('Invalid product count')
            compressed=gzip.compress(data,compresslevel=1,mtime=0)
            archive.with_suffix('.part').write_bytes(compressed);archive.with_suffix('.part').replace(archive)
            result=dict(site=station,start=start,end=end,url=r.url,downloaded_utc=datetime.now(timezone.utc).isoformat(),
                        product_count=count,bytes=len(data),archive=archive.name,sha256=hashlib.sha256(data).hexdigest())
            record.write_text(json.dumps(result,indent=2))
            return result
        except Exception as e:
            if attempt==4: raise
            time.sleep(min(1+attempt*2,8))

if __name__=='__main__':
    # No historical test observations from 2021-23 are targets here. Weather archives include boundary issuances.
    jobs=[(s,span) for span in SPAN for s in SITES]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(fetch,job) for job in jobs]
        for i,item in enumerate(concurrent.futures.as_completed(futures),1):
            rec=item.result()
            if i%10==0 or i==len(jobs): print(i,'of',len(jobs),rec['site'],rec['start'],flush=True)
