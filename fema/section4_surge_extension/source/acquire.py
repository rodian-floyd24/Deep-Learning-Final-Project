"""Create an outcome-blind Florida-model transfer cohort from three named landfall-state portfolios."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from section4_rainfall.claims import acquire as api

EVENTS = [('AL092021','LA',2021,'Hurricane Ida'), ('AL162023','NC',2023,'Tropical Storm Ophelia'), ('AL022024','TX',2024,'Hurricane Beryl')]
COLS = list(dict.fromkeys(api.FEATURES + ['floodEvent']))
ASOF = '2026-11-16'
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def date(col):
    return pd.to_datetime(col,format='mixed',utc=True).dt.normalize()
def filt(state,year):
    return f"state eq '{state}' and yearOfLoss eq {year} and amountPaidOnBuildingClaim gt 0"
def load_page(group,query,cols,skip):
    directory=HERE/group
    directory.mkdir(exist_ok=True)
    token=hashlib.sha256((query+'|'+','.join(cols)).encode()).hexdigest()[:12]
    path=directory/f'{token}_{skip:06d}.json.gz'
    params={'$filter':query,'$top':5000,'$orderby':'id asc','$skip':skip,'$select':','.join(cols),'$inlinecount':'allpages'}
    if not path.exists():
        response=api.fetch(api.BASE,params)
        tmp=path.with_suffix('.partial')
        tmp.write_bytes(gzip.compress(response.content,mtime=0))
        tmp.replace(path)
    data=json.loads(gzip.decompress(path.read_bytes()))
    rows=data['NfipClaims']; total=int(data['metadata']['count'])
    assert len(rows)==min(5000,total-skip) and rows and set(rows[0])==set(cols)
    assert [x['id'] for x in rows]==sorted({x['id'] for x in rows})
    return rows,total,dict(file=str(path.relative_to(HERE)),sha256=sha(path),source=data['metadata']['url'])
def acquire(event):
    atcf,state,year,label=event
    query=filt(state,year)
    rows,count,meta=load_page('features',query,COLS,0)
    log=[meta]
    for skip in range(5000,count,5000):
        more,total,page=load_page('features',query,COLS,skip)
        assert total==count
        rows.extend(more);log.append(page)
    d=pd.DataFrame(rows)
    assert len(d)==count and d.id.is_monotonic_increasing and d.id.is_unique
    assert d.state.eq(state).all() and d.yearOfLoss.eq(year).all() and date(d.asOfDate).eq(pd.Timestamp(ASOF,tz='UTC')).all()
    eligible_labels=[label,'Tropical Storm '+label.split()[-1],'Hurricane '+label.split()[-1]]
    lhs=d.floodEvent.astype('string').str.strip()
    names=lhs.isin(eligible_labels) | lhs.str.fullmatch(fr'{year}-\d{{2}}-{label.split()[-1]}-(?:HU|TS)',na=False)
    codes=d.loc[names,'eventDesignationNumber'].dropna().unique().tolist()
    also=d.eventDesignationNumber.isin(codes)&~names
    note={'all_positive_state_year':count,'explicit_storm':int(names.sum()),'codes_on_named':codes,'without_name_sharing_event_code':int(also.sum()),'other_event_text_sharing_code':lhs[also].fillna('(blank)').value_counts().to_dict(),'pages':log}
    d=d.loc[names].copy()
    loss=date(d.dateOfLoss);opened=date(d.openDate);asof=date(d.asOfDate)
    chronology=loss.dt.year.eq(year)&opened.ge(loss)&opened.le(asof)
    mature=opened.le(asof-pd.DateOffset(years=2))
    include=chronology&mature
    note.update(invalid_chronology=int((~chronology).sum()),insufficient_followup=int((chronology&~mature).sum()),eligible=int(include.sum()))
    d=d.loc[include].copy()
    d['storm']=atcf; d['storm_name']=label.split()[-1]
    d['maturity_days']=(asof-opened).loc[include].dt.days
    fips=d.countyCode.astype('string').str.strip().str.replace(r'\.0$','',regex=True)
    statefp={'TX':'48','LA':'22','NC':'37'}[state]
    valid=fips.str.fullmatch(statefp+r'\d{3}',na=False)
    d['county_fips']=fips.where(valid,'UNKNOWN')
    cutoff=pd.concat([opened,loss+pd.Timedelta(days=1)],axis=1).min(axis=1).loc[include]
    d['cutoff_utc']=cutoff.dt.strftime('%Y-%m-%dT00:00:00Z')
    d['context_id']=d.county_fips+'_'+cutoff.dt.strftime('%Y%m%d')
    note['unknown_county']=int(d.county_fips.eq('UNKNOWN').sum())
    return d,note
def main():
    signature=api.signature()
    with ThreadPoolExecutor(max_workers=3) as jobs:
        results=list(jobs.map(acquire,EVENTS))
    assert api.signature()==signature
    d=pd.concat([item[0] for item in results],ignore_index=True).sort_values('id').reset_index(drop=True)
    assert d.id.is_unique and d.maturity_days.ge(730).all()
    dest=HERE/'claims.parquet'
    temp=dest.with_suffix('.partial'); d.to_parquet(temp,index=False);temp.replace(dest)
    keys=d[['context_id','county_fips','cutoff_utc']].drop_duplicates().sort_values('context_id')
    assert keys.context_id.is_unique
    keys.to_csv(HERE/'keys.csv',index=False)
    proof=dict(release=signature,as_of=ASOF,extracted_utc=datetime.now(timezone.utc).isoformat(),eligible_claims=len(d),inputs_sha256=sha(dest),keys_sha256=sha(HERE/'keys.csv'),outcome_amounts_downloaded=False,by_storm={e[0]:res[1] for e,res in zip(EVENTS,results)})
    (HERE/'receipt.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(d.groupby('storm').agg(claims=('id','size'),contexts=('context_id','nunique'),first_cutoff=('cutoff_utc','min'),last_cutoff=('cutoff_utc','max'),min_maturity=('maturity_days','min')).to_string(),flush=True)
if __name__=='__main__':main()
