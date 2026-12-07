"""Official-source acquisition. Run python -m src.acquire from project root.

Raw JSON response bytes are preserved in deterministic gzip containers. Resume only
within the same recorded metadata snapshot. Archive the project before a new extraction.
Use --cached for strictly offline verification of the frozen snapshot.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import requests
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw'; PROV=ROOT/'provenance'; PAGES=RAW/'pages'
BASE='https://www.fema.gov/api/open/v3/NfipClaims'
FILTER="state eq 'FL' and yearOfLoss ge 2000 and yearOfLoss le 2023"
TOP=10000

def now(): return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def fetch(url,params=None,attempts=4):
    errors=[]
    for i in range(attempts):
        try:
            r=requests.get(url,params=params,timeout=(15,120),headers={'User-Agent':'NFIP-academic-research/1.0 (public data; no reidentification)'})
            r.raise_for_status(); return r
        except requests.RequestException as e:
            errors.append(str(e))
            if i+1<attempts: time.sleep(min(2**(i+1),16))
    raise RuntimeError(f'Failed {url} after {attempts} attempts: {errors}')
def save_json(path,obj): path.write_text(json.dumps(obj,indent=2,default=str))
def metadata():
    j=fetch('https://www.fema.gov/api/open/v1/OpenFemaDataSets',{'$filter':"name eq 'NfipClaims'"}).json()
    return j

def signature(meta):
    x=meta['OpenFemaDataSets'][0]
    return {k:x.get(k) for k in ['name','version','recordCount','lastDataSetRefresh','hash']}


def validate_scope_config(config, manifest=None):
    """Reject a changed research scope rather than silently mixing frozen inputs."""
    frozen={'state':'FL','loss_year_start':2000,'loss_year_end':2023,
            'training_end':2018,'validation_end':2020,'price_year':2025}
    bad={k:(config.get(k),v) for k,v in frozen.items() if config.get(k)!=v}
    if bad: raise ValueError(f'Configuration differs from the specified frozen Section 1 scope: {bad}')
    query=f"state eq '{config['state']}' and yearOfLoss ge {config['loss_year_start']} and yearOfLoss le {config['loss_year_end']}"
    if manifest is not None and manifest.get('filter')!=query:
        raise ValueError('Frozen raw manifest filter does not match the configured research population')
    return query


def validate_cached_page(path, skip, expected, query, top=TOP):
    """Validate existing response bytes and request semantics before a resume."""
    path=Path(path); sidecar=path.with_name(path.name.replace('.json.gz','.request.json'))
    if not sidecar.exists(): raise ValueError(f'Missing request provenance for cached page: {path}')
    request=json.loads(sidecar.read_text()); compressed=path.read_bytes()
    if hashlib.sha256(compressed).hexdigest()!=request.get('file_sha256'):
        raise ValueError(f'Cached page container checksum mismatch: {path}')
    response=gzip.decompress(compressed)
    if hashlib.sha256(response).hexdigest()!=request.get('response_sha256'):
        raise ValueError(f'Cached response checksum mismatch: {path}')
    params=request.get('params',{}); j=json.loads(response); meta=j.get('metadata',{})
    if params.get('$filter')!=query or int(params.get('$skip',0))!=skip or int(params.get('$top',0))!=top or str(params.get('$orderby','')).lower()!='id asc':
        raise ValueError(f'Cached request parameters differ from intended page: {path}')
    if meta.get('filter')!=query or int(meta.get('skip',0))!=skip or int(meta.get('top',0))!=top or str(meta.get('orderby','')).lower()!='id asc':
        raise ValueError(f'Cached response metadata differ from intended page: {path}')
    records=j.get('NfipClaims',[])
    if len(records)!=expected or request.get('records')!=expected:
        raise ValueError(f'Cached page length differs from expected: {path}')
    ids=[r.get('id') for r in records]
    if len(set(ids))!=len(ids) or ids!=sorted(ids): raise ValueError(f'Duplicate/unordered IDs within cached page: {path}')
    return j

def documents():
    urls={
      'fema_dictionary.html':'https://www.fema.gov/openfema-data-page/nfip-redacted-claims-v3',
      'nfip_faq.html':'https://agents.floodsmart.gov/flood-maps-and-data/faqs-about-nfip-data',
      'developer-resources.html':'https://www.fema.gov/about/openfema/developer-resources',
      'terms-conditions.html':'https://www.fema.gov/about/openfema/terms-conditions',
      'api_documentation.html':'https://www.fema.gov/about/openfema/api',
      'counties_census.txt':'https://www2.census.gov/geo/docs/reference/codes2020/national_county2020.txt',
      'bls_series_codes.html':'https://www.bls.gov/cpi/factsheets/cpi-series-ids.htm',
      'bls_published_annual.html':'https://www.bls.gov/regions/mid-atlantic/data/ConsumerPriceIndexAnnualandSemiAnnual_Table.htm',
    }
    register=[]
    for name,u in urls.items():
        p=PROV/name
        if not p.exists():
            try: p.write_bytes(fetch(u,attempts=2).content)
            except Exception as e:
                register.append({'source':name,'url':u,'status':'unavailable','detail':str(e),'retrieved_utc':now()});continue
        register.append({'source':name,'url':u,'status':'saved','detail':str(p.relative_to(ROOT)),'sha256':sha(p),'retrieved_utc':now()})
        if name.endswith('.html'):
            s=BeautifulSoup(p.read_text(),'html.parser');t=s.find('main') or s
            (PROV/(name.removesuffix('.html')+'.txt')).write_text(t.get_text('\n',strip=True))
    s=BeautifulSoup((PROV/'fema_dictionary.html').read_text(),'html.parser')
    tables=s.find_all('table')
    rows=[[c.get_text(' ',strip=True) for c in tr.find_all(['th','td'])] for tr in tables[2].find_all('tr')]
    d=[dict(zip(['name','title','type','description','searchable'],r)) for r in rows[1:]]
    save_json(PROV/'dictionary.json',d)
    pd.DataFrame(d).to_csv(PROV/'data_dictionary.csv',index=False)
    pd.DataFrame(register).to_csv(PROV/'source_register.csv',index=False)
    counties=pd.read_csv(PROV/'counties_census.txt',sep='|',dtype=str)
    counties=counties.loc[counties.STATE.eq('FL')].copy();counties['countyCode']=counties.STATEFP+counties.COUNTYFP
    counties.to_csv(RAW/'florida_counties.csv',index=False)
    return d

def cpi():
    rows=[];requests_log=[]
    for start,end in [(2000,2009),(2010,2019),(2020,2025)]:
        p=RAW/f'bls_CUUR0000SA0_{start}_{end}.json'
        params={'startyear':start,'endyear':end,'annualaverage':'true'}
        u='https://api.bls.gov/publicAPI/v2/timeseries/data/CUUR0000SA0'
        if not p.exists():p.write_bytes(fetch(u,params).content)
        j=json.loads(p.read_text());assert j['status']=='REQUEST_SUCCEEDED',j
        series=j['Results']['series'][0];assert series['seriesID']=='CUUR0000SA0'
        for x in series['data']:
            if x['period']=='M13':rows.append({'year':int(x['year']),'cpi':float(x['value']),'series_id':series['seriesID'],'period':'M13','method':'official published annual average','footnotes':json.dumps(x.get('footnotes',[]))})
        requests_log.append({'url':u,'params':params,'file':str(p.relative_to(ROOT)),'sha256':sha(p)})
    df=pd.DataFrame(rows).sort_values('year');assert set(df.year)==set(range(2000,2026));assert df.year.is_unique and (df.cpi>0).all()
    df['factor_to_2025']=df.loc[df.year.eq(2025),'cpi'].iloc[0]/df.cpi
    df.to_csv(RAW/'cpi_annual.csv',index=False)
    save_json(PROV/'cpi_manifest.json',{'series':'CUUR0000SA0','series_definition':'CPI-U, U.S. city average, all items, not seasonally adjusted (1982–84=100)','period':'M13','retrieved_utc':now(),'requests':requests_log,'fallback':'download.bls.gov bulk file returned 403; BLS public API succeeded','2025_caveat':'Official published M13=321.943. October 2025 M10 unavailable due to lapse in appropriations; annual value is official, not a locally derived 12-month mean.'})

def guard_online_destination(prov=PROV,pages=PAGES):
    """Protect completed snapshots and refuse cached pages without source identity."""
    prov=Path(prov);pages=Path(pages)
    if (prov/'manifest.json').exists():
        raise RuntimeError('Completed frozen snapshot exists. Use --cached to verify it; acquire a new snapshot in a separate empty project copy.')
    if not (prov/'download_checkpoint.json').exists() and pages.exists() and any(pages.glob('page_*')):
        raise RuntimeError('Orphan cached pages have no source-signature checkpoint. Preserve them separately and start in an empty destination; do not adopt them into a new snapshot.')

def acquire_claims(d):
    guard_online_destination(PROV,PAGES)
    validate_scope_config(json.loads((ROOT/'config.json').read_text()))
    before=metadata(); checkpoint=PROV/'download_checkpoint.json'
    count_response=fetch(BASE,{'$filter':FILTER,'$top':1,'$orderby':'id asc','$inlinecount':'allpages'})
    cj=count_response.json();count=int(cj['metadata']['count'])
    sig=signature(before)
    if checkpoint.exists():
        old=json.loads(checkpoint.read_text())
        if old['signature']!=sig or old['count']!=count:raise RuntimeError('Source snapshot changed since checkpoint; preserve old snapshot and start separately.')
    else:
        save_json(PROV/'metadata_start.json',before)
        save_json(PROV/'count_start.json',cj)
        save_json(checkpoint,{'signature':sig,'count':count,'started_utc':now(),'filter':FILTER,'page_size':TOP,'order':'id ASC'})
    def page(skip):
        p=PAGES/f'page_{skip:09d}.json.gz';legacy=PAGES/f'page_{skip:09d}.json';rp=PAGES/f'page_{skip:09d}.request.json'
        params={'$filter':FILTER,'$top':TOP,'$skip':skip,'$orderby':'id asc'}
        if not p.exists():
            # An unverified pre-checkpoint probe is never adopted into a new snapshot.
            r=fetch(BASE,params);data=r.content;src=r.url
            j=json.loads(data);actual=len(j['NfipClaims']);expected=min(TOP,count-skip)
            if actual!=expected:raise RuntimeError(f'Incomplete page at {skip}: {actual} != {expected}')
            with open(str(p)+'.tmp','wb') as f:f.write(gzip.compress(data,mtime=0))
            Path(str(p)+'.tmp').rename(p)
            save_json(rp,{'url':BASE,'params':params,'request_url':src,'retrieved_utc':now(),'records':actual,'response_sha256':hashlib.sha256(data).hexdigest(),'file_sha256':sha(p)})
            # Any legacy probe remains untouched for audit; it is not an acquisition page.
            print(f'Page {skip:,}: {actual:,} records saved',flush=True)
            time.sleep(.3)
        validate_cached_page(p,skip,min(TOP,count-skip),FILTER)
        return p
    # Three bounded workers; small request rate, maximum 10k rows/request.
    with ThreadPoolExecutor(max_workers=3) as ex:paths=list(ex.map(page,range(0,count,TOP)))
    fields=[]
    for x in d:
        typ=x['type'];fields.append(pa.field(x['name'],pa.bool_() if typ=='boolean' else pa.int64() if typ in ['integer','smallint','bigint'] else pa.float64() if typ in ['decimal','double','float','number'] else pa.string()))
    schema=pa.schema(fields);writer=pq.ParquetWriter(RAW/'claims.parquet',schema,compression='zstd')
    ids=set();last=None;n=0;asof=set();page_details=[]
    try:
        for p in paths:
            j=json.loads(gzip.decompress(p.read_bytes()));records=j['NfipClaims'];thisids=[x['id'] for x in records]
            if thisids!=sorted(thisids) or (last is not None and thisids[0]<=last):raise RuntimeError('Identifier order/overlap failure')
            if len(set(thisids))!=len(thisids) or ids.intersection(thisids):raise RuntimeError('Duplicate identifier in retrieval')
            ids.update(thisids);last=thisids[-1];n+=len(records);asof.update(x.get('asOfDate') for x in records)
            # Raw API values are retained exactly in JSON; Arrow types follow the dictionary.
            table=pa.Table.from_pylist(records,schema=schema);writer.write_table(table)
            page_details.append({'file':str(p.relative_to(ROOT)),'sha256':sha(p),'records':len(records),'first_id':thisids[0],'last_id':thisids[-1]})
    finally:writer.close()
    after=metadata();save_json(PROV/'metadata_end.json',after)
    end=fetch(BASE,{'$filter':FILTER,'$top':1,'$orderby':'id asc','$inlinecount':'allpages'}).json();save_json(PROV/'count_end.json',end)
    if signature(after)!=sig or end['metadata']['count']!=count:raise RuntimeError('Source changed during pagination; do not analyze mixed snapshot')
    assert n==count==len(ids)
    manifest={'status':'complete','endpoint':BASE,'version':3,'filter':FILTER,'projection':'all 84 documented fields; full response fields retained losslessly','ordering':'id ASC','page_size':TOP,'records':n,'unique_ids':len(ids),'count_start':count,'count_end':end['metadata']['count'],'source_signature':sig,'snapshot_stable':True,'asOfDate_values':sorted(asof),'started_utc':json.loads(checkpoint.read_text())['started_utc'],'completed_utc':now(),'pages':page_details,'claims_parquet':{'file':'data/raw/claims.parquet','sha256':sha(RAW/'claims.parquet')},'schema':str(schema),'raw_preservation':'gzip of exact JSON response bytes; no projection or coercion in raw page responses','auxiliary_raw_files':[{'file':str(p.relative_to(ROOT)),'sha256':sha(p)} for p in sorted(RAW.glob('*')) if p.is_file() and p.name!='claims.parquet'],'source_row_definition':'FEMA dataset description: flood insurance claims transactions; id is unique record identifier, not property identifier.'}
    save_json(PROV/'manifest.json',manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ['pages','schema']},indent=2),flush=True)
    return manifest

def expand_source_register():
    path=PROV/'source_register.csv'
    register=pd.read_csv(path).to_dict('records') if path.exists() else []
    extras=[('claims_api',BASE,'data/raw/claims.parquet'),('dataset_metadata','https://www.fema.gov/api/open/v1/OpenFemaDataSets','provenance/metadata_start.json')]
    for start,end in [(2000,2009),(2010,2019),(2020,2025)]:
        extras.append((f'bls_api_{start}_{end}',f'https://api.bls.gov/publicAPI/v2/timeseries/data/CUUR0000SA0?startyear={start}&endyear={end}&annualaverage=true',f'data/raw/bls_CUUR0000SA0_{start}_{end}.json'))
    existing={x['source'] for x in register}
    for name,url,local in extras:
        if name not in existing:
            register.append({'source':name,'url':url,'status':'saved','detail':local,'sha256':sha(ROOT/local),'retrieved_utc':now()})
    for name,url in [('nfip_domain_basics','https://www.floodsmart.gov/flood-insurance-basics'),('noaa_ian_report','https://www.nhc.noaa.gov/data/tcr/AL092022_Ian.pdf')]:
        if name not in existing:
            register.append({'source':name,'url':url,'status':'verified official web source by report author','detail':'Domain context only; no held-out cohort EDA','sha256':None,'retrieved_utc':now()})
    pd.DataFrame(register).to_csv(path,index=False)

def verify_cached(root=ROOT):
    root=Path(root); prov=root/'provenance'; raw=root/'data/raw'
    manifest=json.loads((prov/'manifest.json').read_text())
    validate_scope_config(json.loads((root/'config.json').read_text()),manifest)
    assert manifest['status']=='complete' and manifest['snapshot_stable']
    for item in manifest['pages']+[manifest['claims_parquet']]+manifest.get('auxiliary_raw_files',[]):
        p=root/item['file']
        assert p.exists() and sha(p)==item['sha256'], f'Checksum mismatch: {p}'
    # Validate frozen documentation/metadata and request sidecars as well as data bytes.
    frozen_checksums=pd.read_csv(prov/'checksums.csv')
    protected={'dictionary.json','data_dictionary.csv','fema_dictionary.html','metadata_start.json','metadata_end.json','count_start.json','count_end.json','nfip_faq.html','terms-conditions.html','cpi_manifest.json'}
    for row in frozen_checksums.itertuples():
        p=root/row.file
        if p.name in protected or p.name.endswith('.request.json'):
            assert p.exists() and sha(p)==row.sha256, f'Frozen source/provenance checksum mismatch: {p}'
    expected_skips=list(range(0,manifest['records'],manifest['page_size']))
    assert len(manifest['pages'])==len(expected_skips)
    count=0; prior=None; first_times=[]
    for item,skip in zip(manifest['pages'],expected_skips):
        page=validate_cached_page(root/item['file'],skip,min(manifest['page_size'],manifest['records']-skip),manifest['filter'],manifest['page_size'])
        rows=page['NfipClaims']; ids=[x['id'] for x in rows]
        assert prior is None or ids[0]>prior, 'Repeated or missing/reordered source pages'
        assert ids[0]==item['first_id'] and ids[-1]==item['last_id'] and len(rows)==item['records']
        assert all(x['state']=='FL' and 2000<=x['yearOfLoss']<=2023 for x in rows)
        prior=ids[-1];count+=len(rows);first_times.append(page['metadata'].get('rundate'))
    assert count==manifest['records']==manifest['count_start']==manifest['count_end']==manifest['unique_ids']
    assert pq.ParquetFile(raw/'claims.parquet').metadata.num_rows==manifest['records']
    dictionary=json.loads((prov/'dictionary.json').read_text())
    assert set(pq.ParquetFile(raw/'claims.parquet').schema_arrow.names)=={d['name'] for d in dictionary}
    start=json.loads((prov/'metadata_start.json').read_text()); end=json.loads((prov/'metadata_end.json').read_text())
    assert signature(start)==signature(end)==manifest['source_signature']
    c=pd.read_csv(raw/'cpi_annual.csv')
    assert c.year.is_unique and set(c.year)==set(range(2000,2026)) and pd.to_numeric(c.cpi).map(lambda x: x>0 and float('-inf')<x<float('inf')).all()
    assert c.series_id.eq('CUUR0000SA0').all() and c.period.eq('M13').all()
    reference=[]
    for p in sorted(raw.glob('bls_CUUR0000SA0_*.json')):
        j=json.loads(p.read_text());series=j['Results']['series'][0]
        assert j['status']=='REQUEST_SUCCEEDED' and series['seriesID']=='CUUR0000SA0'
        reference.extend((int(v['year']),float(v['value'])) for v in series['data'] if v['period']=='M13')
    assert dict(reference)==dict(zip(c.year,c.cpi)), 'CPI derivative disagrees with original official responses'
    assert ((c.factor_to_2025-c.loc[c.year.eq(2025),'cpi'].iloc[0]/c.cpi).abs()<1e-12).all()
    revalidation_path=prov/'first_page_revalidation.json'
    if revalidation_path.exists():
        audit=json.loads(revalidation_path.read_text()); response_path=root/audit['response_file']
        assert audit['status']=='PASS' and sha(response_path)==audit['response_sha256'], 'First-page audit response checksum/status mismatch'
        current=json.loads(gzip.decompress(response_path.read_bytes()))
        original=json.loads(gzip.decompress((root/manifest['pages'][0]['file']).read_bytes()))
        fingerprint=lambda rows:hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        assert fingerprint(current['NfipClaims'])==fingerprint(original['NfipClaims'])==audit['original_records_sha256']==audit['revalidated_records_sha256']
        assert audit['metadata_before']==audit['metadata_after']==manifest['source_signature']
        assert current['metadata']['count']==audit['filtered_count']==manifest['records']
    # Supplement records the earlier first-page probe without rewriting immutable original provenance.
    save_json(prov/'cached_validation.json',{'status':'PASS','checked_utc':now(),'pages':len(expected_skips),
              'earliest_response_utc':min(v for v in first_times if v),'latest_response_utc':max(v for v in first_times if v),
              'checkpoint_started_utc':manifest['started_utc'],'record_count':count,'request_sidecars_validated':True,
              'schema_matches_dictionary':True,'CPI_matches_original_M13':True,'metadata_refresh_consistent':True})
    print(f"Verified cached snapshot: {manifest['records']:,} claims, exact page/sidecar checksums and parameters, frozen scope, schema, complete official CPI.")
    return manifest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cached',action='store_true',help='Verify frozen local snapshot without any network requests')
    args=parser.parse_args()
    if args.cached: return verify_cached()
    guard_online_destination(PROV,PAGES)
    for p in [RAW,PROV,PAGES]:p.mkdir(parents=True,exist_ok=True)
    validate_scope_config(json.loads((ROOT/'config.json').read_text()))
    d=documents();cpi();acquire_claims(d)
    expand_source_register()
    files=[{'file':str(p.relative_to(ROOT)),'sha256':sha(p),'bytes':p.stat().st_size} for parent in [RAW,PROV] for p in sorted(parent.rglob('*')) if p.is_file() and p.name!='checksums.csv' and not p.name.endswith('.log')]
    pd.DataFrame(files).to_csv(PROV/'checksums.csv',index=False)
if __name__=='__main__':main()
