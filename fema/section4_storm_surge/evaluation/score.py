"""Score the frozen surge-gated forecasts and isolate the value of geographical targeting."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
PROJECT=STUDY.parent
MODEL=STUDY/'model'
ARMS=['baseline','selected','full','fixed25','uniform_training','uniform_equal_budget','scalar','uniform_within_storm']
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def now():return datetime.now(timezone.utc).isoformat()
def write(p,v):
    temp=p.with_suffix('.part')
    temp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    temp.replace(p)

def validate_issues():
    freeze=read(MODEL/'freeze.json')
    assert not freeze['heldout_payments_opened']
    for p,digest in freeze['locked_files_sha256'].items(): assert sha(PROJECT/p)==digest,p
    out={}
    for k in ['test','later']:
        p=MODEL/(k+'_forecasts.parquet')
        receipt=MODEL/(k+'_forecast_receipt.json')
        r=read(receipt)
        assert r['freeze_sha256']==sha(MODEL/'freeze.json') and freeze['frozen_utc']<=r['issued_utc']
        assert r['feature_only'] and 'observed' not in r['columns'] and sha(p)==r['forecasts_sha256']
        for file,digest in r['inputs_sha256'].items(): assert sha(PROJECT/file)==digest
        out[k]=dict(forecasts=sha(p),issue=sha(receipt),n=r['n_claims'])
    return dict(freeze=sha(MODEL/'freeze.json'),protocol=sha(STUDY/'protocol.json'),
                inputs=sha(STUDY/'inputs/receipt.json'),code=sha(Path(__file__)),issued=out)

def load_panel(k):
    f=pd.read_parquet(MODEL/(k+'_forecasts.parquet'))
    if k in ('training','validation'):
        d=pd.read_parquet(STUDY/'inputs/development.parquet')
        source=d[d.split.eq('train' if k=='training' else 'validation')][['id','storm','storm_name','baseline','observed']]
    elif k=='test':
        old=PROJECT/'section4_storm_modalities/comparison'
        assert sha(old/'paired_test.parquet')==read(old/'score_receipt.json')['files_sha256']['paired_test.parquet']
        source=pd.read_parquet(old/'paired_test.parquet',columns=['id','storm','storm_name','baseline','observed'])
    else:
        old=PROJECT/'section4_storm_gap/fresh'
        assert sha(old/'paired_2026.parquet')==read(old/'score_receipt.json')['paired_sha256']
        source=pd.read_parquet(old/'paired_2026.parquet',columns=['id','storm','baseline','observed']).assign(storm_name='Isaias')
    source=source.set_index('id',verify_integrity=True)
    assert set(source.index)==set(f.id) and f.id.is_unique
    source=source.loc[f.id]
    for c in ('storm','baseline'):np.testing.assert_array_equal(f[c],source[c])
    if 'observed' in f:np.testing.assert_array_equal(f.observed,source.observed)
    f['observed']=source.observed.to_numpy()
    f['storm_name']=source.storm_name.to_numpy()
    assert f.observed.gt(0).all() and np.isfinite(f.observed).all()
    # Hypothetical equal-spend allocation within each named event; not an intake predictor.
    storm_ratio=f.groupby('storm').full.transform('sum')/f.groupby('storm').baseline.transform('sum')
    f['uniform_within_storm']=f.baseline*storm_ratio
    assert np.allclose(f.groupby('storm').uniform_within_storm.sum(),f.groupby('storm').full.sum(),rtol=2e-15)
    np.testing.assert_allclose(f.full.sum(),f.uniform_equal_budget.sum(),rtol=2e-15)
    assert np.array_equal(f.surge_ft.ge(6),f.triggered)
    return f

def agg(f,subset):
    counts=f.groupby('storm').size()
    obs=f.observed.sum()
    out=[]; sb=None
    for arm in ARMS:
        p=f[arm]; sev=(p-f.observed).pow(2)
        rmse=np.sqrt(sev.mean())
        storm_rmse=np.sqrt(sev.groupby(f.storm).mean().mean())
        gap=obs-p.sum()
        if arm=='baseline':sb=(rmse,storm_rmse,abs(gap))
        red=sb[2]-abs(gap)
        dc=rmse-sb[0];ds=storm_rmse-sb[1]
        out.append(dict(panel=subset,arm=arm,n=len(f),storms=len(counts),numeric=int(f.surge_ft.notna().sum()),triggered=int(f.triggered.sum()),
                  raised=int(p.gt(f.baseline+1.e-8).sum()),observed=obs,predicted=p.sum(),signed_gap=gap,absolute_gap=abs(gap),gap_reduction=red,
                  pct_gap_closed=100*red/sb[2] if sb[2] else np.nan,claim_rmse=rmse,storm_rmse=storm_rmse,delta_claim_rmse=dc,delta_storm_rmse=ds,
                  joint_pass=bool(red>0 and dc<=0 and ds<=0)))
    return out

def main():
    binding=validate_issues()
    commit=HERE/'commit.json'
    if commit.exists():assert read(commit)['binding']==binding
    else:write(commit,dict(committed=now(),binding=binding))
    frames={k:load_panel(k) for k in ['training','validation','test','later']}
    assert len(set.union(*[set(f.storm) for f in frames.values()]))==sum(f.storm.nunique() for f in frames.values())
    assert sum(len(f) for f in frames.values())==len(set.union(*(set(f.id) for f in frames.values())))
    summary=[];per=[];leave=[];risk=[];target=[]
    for k,f in frames.items():
        summary+=agg(f,k)
        f.to_parquet(HERE/(k+'_pairs.parquet'),index=False)
        for s,g in f.groupby('storm_name',sort=True):
            per+=agg(g,s)
            if k=='test':leave+=agg(f[f.storm_name!=s],s)
        for band,mask in [('No matched numeric range',f.surge_ft.isna()),('Below 6 ft',f.surge_ft.lt(6)),('At least 6 ft',f.triggered)]:
            g=f[mask]
            if len(g):
                risk.append(dict(panel=k,band=band,n=len(g),storms=g.storm.nunique(),baseline=g.baseline.sum(),observed=g.observed.sum(),
                        baseline_gap=g.observed.sum()-g.baseline.sum(),mean_baseline_residual=(g.observed-g.baseline).mean(),underpredicted=g.observed.gt(g.baseline).sum(),
                        baseline_sse=(g.baseline-g.observed).pow(2).sum(),full_sse=(g.full-g.observed).pow(2).sum(),extra_dollars=(g.full-g.baseline).sum()))
        for scope,g in [(k,f),*[(k+'/'+s,h) for s,h in f.groupby('storm_name')]]:
            # Dollar-matched comparison within the indicated scope.
            b=g.baseline; uplift=(g.full-b).sum(); uniform=b*(1+uplift/b.sum())
            assert np.isclose(uniform.sum(),g.full.sum(),rtol=3e-15)
            a=(g.full-g.observed).pow(2); v=(uniform-g.observed).pow(2)
            target.append(dict(panel=scope,n=len(g),storms=g.storm.nunique(),triggered=int(g.triggered.sum()),added_dollars=uplift,
                gated_claim_rmse=np.sqrt(a.mean()),equal_dollar_claim_rmse=np.sqrt(v.mean()),gated_storm_rmse=np.sqrt(a.groupby(g.storm).mean().mean()),
                equal_dollar_storm_rmse=np.sqrt(v.groupby(g.storm).mean().mean())))
    test=frames['test']
    yrs=test.storm.str[-4:].astype(int)
    for key,mask in [('2021–2023',yrs.lt(2024)),('2024',yrs.eq(2024)),('after original validation openings',yrs.ge(2023))]:
        summary+=agg(test[mask],key)
    for name,rows in [('summary',summary),('by_storm',per),('leave_one_out',leave),('trigger_bands',risk),('equal_dollar_comparison',target)]:
        pd.DataFrame(rows).to_csv(HERE/(name+'.csv'),index=False)
    files={p.name:sha(p) for p in list(HERE.glob('*.csv'))+list(HERE.glob('*_pairs.parquet'))}
    write(HERE/'score_receipt.json',dict(status='PASS',scored=now(),commit=sha(commit),files=files))
    print(pd.DataFrame(summary).query("panel=='test'")[['arm','triggered','gap_reduction','claim_rmse','storm_rmse','joint_pass']].to_string(index=False))

if __name__=='__main__':main()
