"""Reconstruct the original whole-storm study panel and outcome-free county/cutoff requests."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
PILOT=PROJECT/'section4_storm_modalities'
FRESH=PROJECT/'section4_storm_gap/fresh'
OUT=ROOT/'inputs'

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def collect():
    pr=json.loads((PILOT/'inputs/receipt.json').read_text())
    fr=json.loads((FRESH/'feature_receipt.json').read_text())
    frames=[]
    roster_path=PILOT/'claims/roster.parquet'
    assert sha(roster_path)==pr['sha256']['claims/roster.parquet']
    roster=pd.read_parquet(roster_path,columns=['id','storm_id','storm_name','county_fips','loss_date','open_date','intake_cutoff_utc'])
    roster=roster.rename(columns={'storm_id':'storm','intake_cutoff_utc':'prior_cutoff'})
    for stem in ['development','test_features']:
        src=PILOT/'inputs'/(stem+'.npz')
        assert sha(src)==pr['sha256']['inputs/'+src.name]
        with np.load(src,allow_pickle=False) as z:
            d=pd.DataFrame({k:z[k] for k in ['id','split','storm','baseline']})
            if stem=='development': d['observed']=z['y']
            else: assert 'y' not in z.files
        before=len(d)
        d=d.merge(roster,on=['id','storm'],validate='one_to_one')
        assert len(d)==before
        frames.append(d)
    for p,k in [('features_2026.parquet','features_sha256'),('cohort_2026.parquet','cohort_2026_sha256')]:
        assert sha(FRESH/p)==fr[k]
    l=pd.read_parquet(FRESH/'features_2026.parquet',columns=['id','baseline']).merge(pd.read_parquet(FRESH/'cohort_2026.parquet'),on='id',validate='one_to_one')
    l=l.rename(columns={'dateOfLoss':'loss_date','openDate':'open_date','countyCode':'county_fips'}).assign(split='later')
    frames.append(l[['id','baseline','storm','storm_name','loss_date','open_date','county_fips','split']])
    joined=pd.concat(frames,ignore_index=True)
    loss=pd.to_datetime(joined.loss_date,utc=True).dt.normalize()
    opened=pd.to_datetime(joined.open_date,utc=True).dt.normalize()
    assert loss.le(opened).all() and not loss.dt.year.eq(2025).any()
    cutoff=(loss+pd.Timedelta(days=1)).where(loss.lt(opened),opened)
    m=joined.split.ne('later')
    assert pd.to_datetime(joined.loc[m,'prior_cutoff'],utc=True).eq(cutoff[m]).all()
    assert cutoff.le(opened).all() and not cutoff.dt.year.eq(2025).any()
    assert joined.groupby('split').size().to_dict()=={'later':152,'test':106619,'train':21362,'validation':5980}
    assert joined.id.is_unique and joined.groupby('storm').split.nunique().max()==1
    joined['county_fips']=joined.county_fips.astype(str).str.replace(r'\.0$','',regex=True)
    assert joined.county_fips.str.fullmatch(r'12\d{3}').all()
    joined['cutoff_utc']=cutoff.dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    joined['context_id']=joined.county_fips+'_'+cutoff.dt.strftime('%Y%m%d')
    return joined.drop(columns=['prior_cutoff'])

def main():
    j=collect()
    keys=j[['context_id','county_fips','cutoff_utc']].drop_duplicates().sort_values(['cutoff_utc','county_fips'])
    assert keys.context_id.is_unique
    keys.to_csv(OUT/'context_keys.csv',index=False)
    print(len(keys),'county-cutoffs;',keys.cutoff_utc.nunique(),'distinct cutoffs')
if __name__=='__main__':main()
