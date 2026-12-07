"""Acquire complete state-year intake records and screen records for nine untouched event identities."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timezone
import json
import gzip
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0,str(PROJECT))
from section4_surge_extension.source import acquire as release
from section4_storm_modalities.claims.roster import cyclone_ids

# Store new download pages in this run. The previous acquisition code is imported without editing its files.
release.HERE=HERE
CANDIDATES = [
    ('TX',2017,'Harvey'), ('NC',2018,'Florence'), ('LA',2019,'Barry'), ('NC',2019,'Dorian'),
    ('LA',2020,'Laura'), ('LA',2020,'Delta'), ('LA',2020,'Zeta'), ('RI',2021,'Henri'), ('TX',2024,'Alberto')]
ASOF = release.ASOF
FL_SOURCE=PROJECT/'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts/data/processed/cohort.parquet'
OLD_HYBRID=PROJECT/'section4_rainfall/models/run_01'
PRIOR_CLAIMS=PROJECT/'section4_surge_extension/source/claims.parquet'
COLS = release.COLS
STATES={'TX':'48','NC':'37','LA':'22','RI':'44'}

def pages(key,group,cols):
    state,year=key
    query=release.filt(state,year)
    rows,count,proof=release.load_page(group,query,cols,0)
    parts=[(rows,count,proof)]
    with ThreadPoolExecutor(3) as workers:
        parts.extend(workers.map(lambda skip:release.load_page(group,query,cols,skip),range(5000,count,5000)))
    assert all(n==count for _,n,_ in parts)
    data=pd.DataFrame.from_records(r for part,_,_ in parts for r in part)
    assert len(data)==count and data.id.is_unique and data.id.is_monotonic_increasing
    return data,[p for _,_,p in parts]

def norm(series):
    return series.astype('string').str.strip().str.replace(r'\.0$','',regex=True).replace({'':'','0':'','nan':''}).fillna('')

def filter_event(d,st,year,name,atcf,fl,prior_ids):
    lhs=d.floodEvent.astype('string').str.strip()
    aliases=['Hurricane '+name,'Tropical Storm '+name]
    if (st,year,name)==('TX',2024,'Alberto'):
        aliases.append('June TS Alberto')
    explicit=lhs.isin(aliases) | lhs.str.fullmatch(fr'{year}-\d{{2}}-{name}-(?:HU|TS)',case=False,na=False)
    selected=d.loc[explicit].copy()
    same_name=fl.loss_year.eq(year)&fl.floodEvent.astype('string').str.contains(r'\b'+name+r'\b',case=False,regex=True,na=False)
    shared_codes={}
    overlaps=[]
    for col in ['eventDesignationNumber','ficoNumber']:
        codes=set(norm(selected[col]))-{''}
        others=norm(d[col]).isin(codes)&~explicit
        matched=norm(fl[col]).isin(codes)&fl.loss_year.eq(year)
        shared_codes[col]=dict(codes=sorted(codes),state_year_non_named_rows_with_same_code=int(others.sum()),hybrid_rows_with_code=int((matched&fl.used).sum()))
        overlaps.append(matched)
    overlap=fl.used&(same_name|overlaps[0]|overlaps[1])
    status='eligible' if not overlap.any() else 'original hybrid storm overlap'
    note=dict(status=status,storm=atcf,state=st,year=year,name=name,all_positive_state_year=len(d),explicit_storm=len(selected),
              source_labels=lhs[explicit].value_counts().to_dict(),matching_name_fl_count=int(same_name.sum()),hybrid_name_or_code_rows=int(overlap.sum()),code_check=shared_codes)
    if selected.empty:note['status']='no explicit storm labels'
    if note['status']!='eligible':
        return pd.DataFrame(),note
    loss=release.date(selected.dateOfLoss)
    opened=release.date(selected.openDate)
    asof=release.date(selected.asOfDate)
    valid=loss.dt.year.eq(year)&opened.ge(loss)&opened.le(asof)
    mature=opened.le(asof-pd.DateOffset(years=2))
    keep=valid&mature
    note.update(invalid_chronology=int((~valid).sum()),insufficient_followup=int((valid&~mature).sum()),eligible=int(keep.sum()))
    x=selected.loc[keep].copy()
    cutoff=pd.concat([opened,loss+pd.Timedelta(days=1)],axis=1).min(axis=1).loc[keep]
    x['storm']=atcf
    x['storm_name']=name
    x['maturity_days']=(asof-opened).loc[keep].dt.days
    x['cutoff_utc']=cutoff.dt.strftime('%Y-%m-%dT00:00:00Z')
    county=norm(x.countyCode)
    x['county_fips']=county.where(county.str.fullmatch(STATES[st]+r'\d{3}'),'UNKNOWN')
    x['context_id']=x.county_fips+'_'+cutoff.dt.strftime('%Y%m%d')
    assert not x.id.isin(prior_ids).any()
    note.update(unknown_county=int(x.county_fips.eq('UNKNOWN').sum()),prior_claim_id_overlap=0,
          min_days=int(x.maturity_days.min()),max_days=int(x.maturity_days.max()),first_loss=loss[keep].min().isoformat(),last_loss=loss[keep].max().isoformat())
    return x,note

def main():
    signature=release.api.signature()
    keys=sorted(set((st,year) for st,year,_ in CANDIDATES))
    with ThreadPoolExecutor(3) as pool: groups=dict(zip(keys,pool.map(lambda key:pages(key,'features',COLS),keys)))
    assert signature==release.api.signature()
    fl=pd.read_parquet(FL_SOURCE,columns=['id','loss_year','dateOfLoss','floodEvent','eventDesignationNumber','ficoNumber'])
    compare={c:np.load(OLD_HYBRID/f'common_{c}_ids.npy') for c in ['train','validation']}
    prior_ids=set(np.concatenate(list(compare.values()))) | set(pd.read_parquet(PRIOR_CLAIMS,columns=['id']).id)
    for f in ['development','test_features','later_features']:
        prior_ids.update(pd.read_parquet(PROJECT/f'section4_storm_surge/inputs/{f}.parquet',columns=['id']).id)
    fl['used']=fl.id.isin(set(np.concatenate(list(compare.values()))))
    lookup=cyclone_ids()
    prev=pd.read_csv(PROJECT/'section4_storm_surge/inputs/coverage.csv')
    prior_storms=set(prev.storm) | set(pd.read_parquet(PRIOR_CLAIMS,columns=['storm']).storm)
    sets=[];logs={}
    for state,year,name in CANDIDATES:
        atcf=lookup[year,name.upper()]
        assert atcf not in prior_storms
        d,pg=groups[state,year]
        assert d.state.eq(state).all() and d.yearOfLoss.eq(year).all() and release.date(d.asOfDate).eq(pd.Timestamp(ASOF,tz='UTC')).all()
        x,note=filter_event(d,state,year,name,atcf,fl,prior_ids)
        if not x.empty: sets.append(x)
        logs[atcf]=note
    data=pd.concat(sets,ignore_index=True).sort_values('id').reset_index(drop=True)
    assert data.id.is_unique and data.maturity_days.ge(730).all() and data.yearOfLoss.lt(2025).all()
    tables=data[['context_id','county_fips','cutoff_utc']].drop_duplicates().sort_values('context_id')
    assert tables.context_id.is_unique
    data.to_parquet(HERE/'claims.parquet.partial',index=False)
    (HERE/'claims.parquet.partial').replace(HERE/'claims.parquet')
    tables.to_csv(HERE/'keys.csv',index=False)
    receipt=dict(release=signature,as_of=ASOF,acquired_utc=datetime.now(timezone.utc).isoformat(),outcome_amounts_downloaded=False,
        eligible_claims=len(data),eligible_storms=data.storm.nunique(),keys_sha256=release.sha(HERE/'keys.csv'),inputs_sha256=release.sha(HERE/'claims.parquet'),
        prior_fl_release_sha256=release.sha(FL_SOURCE),prior_storms=sorted(prior_storms),prior_id_count=len(prior_ids),
        hybrid_fit_selection_sizes={k:len(v) for k,v in compare.items()},by_storm=logs,
        state_year_features={f'{st}_{yr}':pg for (st,yr),(_,pg) in groups.items()},
        fields=COLS,source_code_sha256=release.sha(Path(__file__)))
    (HERE/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(data.groupby(['storm','storm_name']).agg(n=('id','size'),dates=('cutoff_utc','nunique'),min_days=('maturity_days','min')).to_string(),flush=True)
if __name__=='__main__': main()
