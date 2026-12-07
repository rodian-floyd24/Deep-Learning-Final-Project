"""Compare committed intake forecasts on identical whole-storm cohorts."""
from datetime import datetime, timezone
import hashlib
import json
from math import fsum, sqrt
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PROJECT = STUDY.parent
PREVIOUS = PROJECT/'section4_storm_modalities'
ORIG = PREVIOUS/'models/run_01'
MODEL = STUDY/'model'
ARMS = ['baseline','scalar','selected','full']


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def metrics(frame, arm):
    obs=frame.observed.to_numpy(dtype=float)
    pred=frame[arm].to_numpy(dtype=float)
    residual=obs-pred
    sums=np.square(residual)
    index,counts=np.unique(frame.storm,return_counts=True)
    groups=frame.groupby('storm',sort=True).indices
    storm_mse=[fsum(sums[groups[s]])/n for s,n in zip(index,counts)]
    return dict(n=len(frame),storms=len(index),observed=fsum(obs),predicted=fsum(pred),
                signed_gap=fsum(residual),absolute_gap=abs(fsum(residual)),
                claim_rmse=sqrt(fsum(sums)/len(frame)),storm_rmse=sqrt(fsum(storm_mse)/len(storm_mse)))


def compare(frame, label, omit=''):
    baseline=metrics(frame,'baseline')
    out=[]
    for arm in ARMS:
        r=metrics(frame,arm)
        r['gap_reduction']=baseline['absolute_gap']-r['absolute_gap']
        r['pct_gap_closed']=100*r['gap_reduction']/baseline['absolute_gap'] if baseline['absolute_gap'] else np.nan
        r['delta_claim_rmse']=r['claim_rmse']-baseline['claim_rmse']
        r['delta_storm_rmse']=r['storm_rmse']-baseline['storm_rmse']
        r['passes_all_three']=bool(r['gap_reduction']>0 and r['delta_claim_rmse']<=0 and r['delta_storm_rmse']<=0)
        out.append(dict(period=label,omitted=omit,arm=arm,**r))
    return out


def verify_reference():
    r=read(PREVIOUS/'comparison/score_receipt.json')
    assert r['status']=='PASS'
    assert sha(PREVIOUS/'comparison/paired_test.parquet')==r['files_sha256']['paired_test.parquet']
    assert sha(ORIG/'heldout_forecasts.parquet')==read(ORIG/'heldout_receipt.json')['forecasts_sha256']
    assert sha(ORIG/'validation_pairs.parquet')==read(ORIG/'model_freeze.json')['files_sha256']['validation_pairs.parquet']


def join_preds(src, path):
    preds=pd.read_parquet(path,columns=['id','baseline','selected','full'])
    assert preds.id.is_unique and src.id.is_unique
    assert set(preds.id)==set(src.id)
    p=preds.set_index('id').loc[src.id]
    np.testing.assert_array_equal(p.baseline,src.baseline)
    src=src.copy()
    src[['selected','full']]=p[['selected','full']].to_numpy()
    assert np.isfinite(src[ARMS+['observed']]).all().all()
    assert src[ARMS+['observed']].gt(0).all().all()
    return src


def run():
    verify_reference()
    issuance=read(MODEL/'test_forecast_receipt.json')
    freeze=read(MODEL/'freeze.json')
    assert issuance['feature_only'] and not freeze['test_outcomes_accessed']
    assert issuance['forecast_sha256']==sha(MODEL/'test_forecasts.parquet')
    assert issuance['freeze_sha256']==sha(MODEL/'freeze.json')
    assert freeze['files_sha256']['validation_forecasts.parquet']==sha(MODEL/'validation_forecasts.parquet')
    paths=[MODEL/'test_forecast_receipt.json',MODEL/'test_forecasts.parquet',MODEL/'validation_forecasts.parquet',MODEL/'freeze.json',
           ORIG/'heldout_forecasts.parquet',PREVIOUS/'comparison/paired_test.parquet',ORIG/'validation_pairs.parquet',
           HERE/'design.json',Path(__file__)]
    binding={str(p.relative_to(PROJECT)):sha(p) for p in paths}
    scalar=float(read(ORIG/'model_freeze.json')['scalar'])
    cols=['id','storm','baseline','scalar','observed']
    test_src=pd.read_parquet(PREVIOUS/'comparison/paired_test.parquet',columns=cols+['storm_name','loss_date'])
    test=join_preds(test_src,MODEL/'test_forecasts.parquet')
    val=join_preds(pd.read_parquet(ORIG/'validation_pairs.parquet',columns=cols),MODEL/'validation_forecasts.parquet')
    original_forecasts=pd.read_parquet(ORIG/'heldout_forecasts.parquet',columns=['id','storm','baseline','scalar']).set_index('id')
    np.testing.assert_array_equal(test[['storm','baseline','scalar']],original_forecasts.loc[test.id,['storm','baseline','scalar']])
    for df in [val,test]:
        np.testing.assert_array_equal(df['scalar'],df['baseline']*scalar)
    assert test.loss_date.dt.year.between(2021,2024).all() and len(test)==106619 and test.storm.nunique()==12
    assert not set(test.storm) & set(val.storm)
    min_date=test.groupby('storm').loss_date.min()
    partitions={
        '2020 validation':val,
        '2021-2024':test,
        '2021-2023':test[test.loss_date.dt.year<2024],
        '2024':test[test.loss_date.dt.year==2024],
        'After comparator validation openings':test[test.storm.isin(min_date.index[min_date.gt('2023-08-11')])]
    }
    summary=[row for key,df in partitions.items() for row in compare(df,key)]
    storms=[]; omissions=[]
    for name,rows in test.groupby('storm_name'):
        storms.extend(compare(rows,name))
        omissions.extend(compare(test[test.storm_name!=name],'2021-2024',name))
    for arm in ARMS:
        z=pd.DataFrame(storms).query('arm==@arm')
        ref=metrics(test,arm)
        for col in ['observed','predicted','signed_gap']:
            np.testing.assert_allclose(z[col].sum(),ref[col],rtol=2e-14,atol=.00005)
        np.testing.assert_allclose(np.sqrt(np.average(z.claim_rmse**2,weights=z.n)),ref['claim_rmse'],rtol=2e-14)
        np.testing.assert_allclose(np.sqrt(np.mean(z.claim_rmse**2)),ref['storm_rmse'],rtol=2e-14)
    with tempfile.TemporaryDirectory(dir=HERE) as stage:
        temp=Path(stage)
        for file, rows in [('summary.csv',summary),('by_storm.csv',storms),('leave_one_out.csv',omissions)]:
            pd.DataFrame(rows).to_csv(temp/file,index=False)
        test.to_parquet(temp/'paired_test.parquet',index=False)
        files={f.name:sha(f) for f in temp.iterdir()}
        for f in temp.iterdir():
            f.replace(HERE/f.name)
    receipt=dict(status='PASS',scored_utc=datetime.now(timezone.utc).isoformat(),input_hashes=binding,
                 files=files,source_scalar=scalar,validation_n=len(val),test_n=len(test),n_storms=test.storm.nunique())
    (HERE/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(pd.DataFrame(summary).query("period=='2021-2024'").to_string(index=False))

if __name__=='__main__':
    run()
