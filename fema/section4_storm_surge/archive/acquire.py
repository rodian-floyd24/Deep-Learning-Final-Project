"""Discover all Atlantic NHC English public advisories by historical date, independently of claim event."""
import gzip
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime as dt, timezone, timedelta
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
NHC='https://www.nhc.noaa.gov'
AFOS='https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py'
UTC=timezone.utc
def h(raw): return hashlib.sha256(raw).hexdigest()
def stamp():return dt.now(UTC).isoformat()
def get(url,path,params=None):
    path=HERE/path
    receipt=path.with_suffix('.json')
    if path.exists() and receipt.exists():
        raw=gzip.decompress(path.read_bytes())
        assert h(raw)==json.loads(receipt.read_text())['sha256']
        return raw
    path.parent.mkdir(parents=True,exist_ok=True)
    error=None
    for i in range(4):
        try:
            r=requests.get(url,params=params,timeout=(9,35));r.raise_for_status()
            raw=r.content
            path.write_bytes(gzip.compress(raw,mtime=0))
            receipt.write_text(json.dumps(dict(url=r.url,sha256=h(raw),fetched_utc=stamp(),length=len(raw)))+'\n')
            return raw
        except requests.RequestException as e: error=e;time.sleep(.4*(i+1))
    raise error

def cutoffs():
    values=pd.read_csv(STUDY/'inputs/context_keys.csv',usecols=['cutoff_utc']).cutoff_utc
    return sorted(set(pd.to_datetime(values,utc=True).tolist()))

def storm_indices(year):
    yr=f'{NHC}/archive/{year}/'; raw=get(yr,f'indices/{year}.html.gz')
    soup=BeautifulSoup(raw,'html.parser')
    cells=soup.select('td[headers~="at"],td[headers~="al"]')
    assert cells, (year,'no Atlantic link table')
    links=[]
    for cell in cells:
        for a in cell.select('a[href]'):
            url=urljoin(yr,a['href'].split('?')[0])
            if re.search(r'/[A-Z0-9_-]+\.shtml$',url,re.I): links.append((year,url))
    assert len(links)==len(set(links)) and len(links)>=8,(year,len(links))
    return links

def products(pair):
    yr,url=pair
    path=f"indices/{yr}_{url.rsplit('/',1)[-1]}.gz"
    raw=get(url,path)
    # Inline archive index metadata explicitly associates timestamp and product link.
    pattern=r'<!--\s*(\d{8})\s+(\d{4,5})\s*-->\s*<a\s+href="([^"]*?/((al\d{6})\.public(?:_[a-z]+)?\.\d+\.shtml))\??"[^>]*>([^<]+)</a>'
    offset={'AST':-4,'EDT':-4,'EST':-5,'CDT':-5,'CST':-6,'ADT':-3,'GMT':0,'UTC':0,'CVT':-1}
    rows=[dict(storm_id=sid.upper(),advisory_id=aid.replace('.shtml',''),source_url=urljoin(url,link),index_utc=dt.strptime(d+f'{int(t):04d}','%Y%m%d%H%M').replace(tzinfo=timezone(timedelta(hours=offset[display.strip().split()[-1].upper()]))).astimezone(UTC),index_path=path)
          for d,t,link,aid,sid,display in re.findall(pattern,raw.decode('utf-8','replace'),re.I)]
    candidates=re.findall(r'href="([^"]*?al\d{6}\.public(?:_[a-z]+)?\.\d+\.shtml)\??"',raw.decode('utf-8','replace'),re.I)
    assert len(candidates)==len(rows) and rows,(url,len(rows),len(candidates))
    return rows

def parallel(func,jobs,n):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(func,jobs))

def acquire_indices():
    cut=cutoffs()
    yrs=sorted({t.year for t in cut})
    assert 2025 not in yrs
    urls=[x for group in parallel(storm_indices,yrs,4) for x in group]
    print(len(urls),'system indices',flush=True)
    parallel(lambda yz: get(yz[1],f"indices/{yz[0]}_{yz[1].rsplit('/',1)[-1]}.gz"),urls,8)
    lists=parallel(products,urls,6)
    frame=pd.DataFrame([r for rows in lists for r in rows]).drop_duplicates()
    assert frame.advisory_id.is_unique
    frame.to_csv(HERE/'nhc_basin_index.csv',index=False)
    # Retrieve all potential leading versions, including neighbors straddling either availability boundary.
    href=set()
    for ck in cut:
        window=frame[(frame.index_utc>=ck-timedelta(hours=28)) & (frame.index_utc<=ck+timedelta(hours=3))]
        for _,g in window.groupby('storm_id'):
            inside=g[(g.index_utc>=ck-timedelta(hours=25)) & (g.index_utc<=ck-timedelta(hours=1))]
            end=inside.index_utc.max()-timedelta(hours=4) if len(inside) else ck-timedelta(hours=25)
            href.update(g.loc[g.index_utc>=end,'source_url'])
    df=frame[frame.source_url.isin(href)].sort_values('index_utc')
    df.to_csv(HERE/'candidate_index.csv',index=False)
    def one(r):
        key=f'html/{r.advisory_id}.html.gz'
        raw=get(r.source_url,key)
        txt=BeautifulSoup(raw,'html.parser').select_one('pre')
        assert txt and len(txt.get_text())>800,r
    parallel(one,list(df.itertuples()),6)
    print('Downloaded',len(df),'candidate primary products',flush=True)

def acquire_afos():
    # Query every Atlantic public-advisory slot. PTC, tropical/subtropical/post-tropical names all included.
    cuts=cutoffs()
    days=sorted({(t+timedelta(days=k)).date() for t in cuts for k in [-2,-1,0]})
    blocks=[]
    for day in days:
        if blocks and (day-blocks[-1][-1]).days==1 and len(blocks[-1])<5: blocks[-1].append(day)
        else:blocks.append([day])
    jobs=[(i,group[0],group[-1]+timedelta(days=1)) for group in blocks for i in range(1,6)]
    def fetch(x):
        i,first,last=x;pil=f'TCPAT{i}'
        params=dict(pil=pil,sdate=f'{first}T00:00Z',edate=f'{last}T00:00Z',fmt='text',limit=250,order='asc')
        path=f'afos/{pil}_{first}_{last}.txt.gz'
        raw=get(AFOS,path,params)
        assert raw.count(b'\x03')<250 and b'<html' not in raw[:400].lower(),path
        return raw.count(b'\x03')
    counts=parallel(fetch,jobs,6)
    print('AFOS',len(jobs),'queries',sum(counts),'archived products',flush=True)

if __name__=='__main__':
    import sys
    (acquire_indices if sys.argv[1]=='nhc' else acquire_afos)()
