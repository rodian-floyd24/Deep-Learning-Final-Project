"""Independently check the frozen cells and the development checkpoint using only pre-2021 payments."""
from math import fsum, isclose, sqrt
from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
META=PROJECT/'section4_rainfall/claims/prepared'
PILOT=PROJECT/'section4_storm_modalities'
def hashed(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def close(first,second,field):
    assert isclose(first,second,rel_tol=2e-12,abs_tol=2e-7),field
def make_cell(row,t):
    c,n=row.coverage_nominal,row.policyCount
    if pd.notna(n) and np.isfinite(n) and n>1: name='multipolicy'
    elif pd.isna(c) or not np.isfinite(c) or c<0: name='coverage_missing'
    elif c>250000: name='coverage_over_250k'
    else: name='coverage_through_250k'
    band=1+int(row.baseline>t[0])+int(row.baseline>t[1])
    return f'{name}/{band}'
def main():
    freeze=json.loads((HERE/'freeze.json').read_text())
    receipt=json.loads((HERE/'test_forecast_receipt.json').read_text())
    assert hashed(HERE/'freeze.json')==receipt['freeze_sha256']
    assert hashed(HERE/'test_forecasts.parquet')==receipt['forecast_sha256']
    for key,h in freeze['fit_inputs_sha256'].items():assert hashed(PROJECT/key)==h
    for key,h in freeze['files_sha256'].items():assert hashed(HERE/key)==h
    with np.load(PILOT/'inputs/development.npz',allow_pickle=False) as dev:
        orig=pd.DataFrame({k:dev[k] for k in ['id','storm','split','baseline','y']})
    meta=pd.concat([pd.read_parquet(META/f'metadata_{split}.parquet',columns=['id','coverage_nominal','policyCount'])
                    for split in ['train','validation']],ignore_index=True)
    data=orig.merge(meta,on='id',validate='one_to_one',how='left',indicator=True)
    assert data['_merge'].eq('both').all()
    train=data[data.split=='train'].copy()
    t=train.baseline.quantile([1/3,2/3],interpolation='linear').to_numpy()
    np.testing.assert_array_equal(t,freeze['baseline_tertiles'])
    data['cell']=[make_cell(row,t) for row in data.itertuples()]
    train=data[data.split=='train'].copy()
    weights=train.groupby('storm').size().rdiv(1.)
    pure={}
    for key in freeze['cell_multiplier']:
        sub=train[train.cell==key]
        if len(sub):
            w=sub.storm.map(weights)
            n=fsum(w)**2/fsum(w*w)
            r=fsum(w*sub.y)/fsum(w*sub.baseline)
            m=min(2.,max(.5,(n*r+100.)/(n+100.)))
        else:m=1.
        pure[key]=m
        close(m,freeze['cell_multiplier'][key],key)
    val=data[data.split=='validation'].copy()
    out=pd.read_parquet(HERE/'validation_forecasts.parquet').set_index('id').loc[val.id]
    np.testing.assert_array_equal(out.observed,val.y)
    np.testing.assert_array_equal(out.baseline,val.baseline)
    np.testing.assert_array_equal(out.cell,val.cell)
    ref=pd.read_csv(HERE/'validation_selection.csv').set_index('weight')
    records=[]
    for weight in [0.,.25,.50,.75,1.]:
        pred=val.baseline * (1. + weight*(val.cell.map(pure)-1.))
        errs=(pred-val.y)**2
        by_storm=[fsum(errs[val.storm==s])/(val.storm==s).sum() for s in set(val.storm)]
        metrics=dict(claim_rmse=sqrt(fsum(errs)/len(errs)),storm_rmse=sqrt(fsum(by_storm)/len(by_storm)),abs_gap=abs(fsum(val.y)-fsum(pred)))
        for field,value in metrics.items():close(value,ref.loc[weight,field],field)
        records.append({'weight':weight,**metrics})
    b=records[0]
    admissible=[r for r in records if r['claim_rmse']<=b['claim_rmse'] and r['storm_rmse']<=b['storm_rmse']]
    assert min(admissible,key=lambda r:(r['abs_gap'],r['weight']))['weight']==freeze['selected_weight']
    test=pd.read_parquet(HERE/'test_forecasts.parquet')
    assert test.id.is_unique and set(test.columns)=={'id','storm','cell','baseline','full','selected','full_multiplier'}
    assert set(test.storm).isdisjoint(set(data.storm)) and set(test.id).isdisjoint(set(data.id))
    with np.load(PILOT/'inputs/test_features.npz',allow_pickle=False) as f:
        assert 'y' not in f
        for field in ['id','storm','baseline']:np.testing.assert_array_equal(f[field],test[field])
    mult=test.cell.map(pure)
    np.testing.assert_allclose(mult,test.full_multiplier,rtol=2e-12)
    np.testing.assert_allclose(test.full,test.baseline*mult,rtol=2e-12)
    np.testing.assert_allclose(test.selected,test.baseline*(1+freeze['selected_weight']*(mult-1)),rtol=2e-12)
    result=dict(status='PASS',verified_utc=datetime.now(timezone.utc).isoformat(),training_cells=len(pure),
                weights_reconstructed=len(records),selected_weight=freeze['selected_weight'],development_rows=len(data),
                forecast_rows=len(test),forecast_storms=test.storm.nunique(),heldout_payments_read=False,
                feature_only_hash=receipt['forecast_sha256'],freeze_sha256=receipt['freeze_sha256'])
    (HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
