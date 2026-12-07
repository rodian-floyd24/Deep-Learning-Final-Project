"""Commit the two frozen predictions before requesting the external cohorts' payments."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PROJECT=ROOT.parent
PUB=ROOT/'weather/published'
GEO=ROOT/'geography'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def main():
    freeze=PROJECT/'section4_storm_surge/model/freeze.json'
    params=read(freeze)
    factor=params['full_multiplier'];threshold=params['threshold_ft']
    assert factor==1.1377036499805193 and threshold==6.0
    proof=read(ROOT/'hybrid/baseline.json')
    assert proof['output_sha256']==sha(ROOT/'hybrid/baseline.parquet') and proof['input_sha256']==sha(ROOT/'source/claims.parquet')
    assert proof['observed_id_overlap']==0
    for name,h in read(PUB/'receipt.json')['release_sha256'].items():assert sha(PUB/name)==h
    assert read(GEO/'mapping_receipt.json')['sha256']['matches.csv']==sha(GEO/'matches.csv')
    active=pd.read_csv(PUB/'active_forecasts.csv')
    assert not active.duplicated(['cutoff_utc','storm_id']).any(), 'Multiple equal-time versions require reconciliation'
    cutoff=pd.to_datetime(active.cutoff_utc,utc=True)
    issue=pd.to_datetime(active.issued_utc,utc=True)
    available=pd.to_datetime(active.available_utc,utc=True)
    assert (available+pd.Timedelta(0)<cutoff).all() and (issue>cutoff-pd.Timedelta(days=1)).all() and (available>=issue+pd.Timedelta(hours=1)).all()
    geo=pd.read_csv(GEO/'matches.csv',dtype={'county_fips':str})
    source=active[['cutoff_utc','advisory_id','available_utc']].merge(geo,on='advisory_id').sort_values(['cutoff_utc','county_fips','upper_ft','advisory_id','segment'],ascending=[True,True,False,True,True])
    local=source.drop_duplicates(['cutoff_utc','county_fips'])[['cutoff_utc','county_fips','upper_ft','segment','advisory_id','available_utc']].rename(columns={'upper_ft':'surge_ft'})
    keys=pd.read_csv(ROOT/'source/keys.csv',dtype={'county_fips':str})
    info=keys.merge(local,how='left',on=['cutoff_utc','county_fips'],validate='one_to_one')
    info.to_csv(HERE/'county_forecasts.csv',index=False)
    d=pd.read_parquet(ROOT/'source/claims.parquet',columns=['id','storm','storm_name','yearOfLoss','county_fips','cutoff_utc','context_id','maturity_days'])
    cases=d.merge(pd.read_parquet(ROOT/'hybrid/baseline.parquet')[['id','baseline']],how='left',on='id',validate='one_to_one').merge(info,how='left',on=['context_id','cutoff_utc','county_fips'],validate='many_to_one')
    assert len(cases)==read(ROOT/'source/receipt.json')['eligible_claims'] and cases.baseline.gt(0).all() and np.isfinite(cases.baseline).all()
    assert not set(cases.storm)&set(params['fit_storms']+params['validation_storms'])
    cases['triggered']=cases.surge_ft.ge(threshold)
    cases['adjusted']=cases.baseline.where(~cases.triggered,cases.baseline*factor)
    assert cases.groupby('storm').triggered.sum().gt(0).all()
    receipt=HERE/'issue.json';out=HERE/'issued.parquet'
    if receipt.exists():
        assert sha(out)==read(receipt)['issued_sha256'] and cases.equals(pd.read_parquet(out))
        return
    cases.to_parquet(out,index=False)
    files=[ROOT/'design.json',ROOT/'source/receipt.json',ROOT/'cohort/florida_screen.json',ROOT/'hybrid/baseline.json',ROOT/'hybrid/replay.json',freeze,PUB/'receipt.json',GEO/'mapping_receipt.json',HERE/'county_forecasts.csv',Path(__file__),HERE/'score.py']
    manifest=dict(issued_utc=datetime.now(timezone.utc).isoformat(),issued_sha256=sha(out),factor=factor,threshold=threshold,
                  payments_requested=False,n=len(cases),inputs_sha256={str(p.relative_to(PROJECT)):sha(p) for p in files})
    receipt.write_text(json.dumps(manifest,indent=2)+'\n')
    print(cases.groupby('storm_name').triggered.agg(['size','sum']).to_string(),flush=True)
if __name__=='__main__':main()
