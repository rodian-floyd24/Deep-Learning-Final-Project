"""Independently reproduce fitting and all outcome-free forecast vectors for the surge experiment."""
from pathlib import Path
from datetime import datetime, timezone
from math import fsum, sqrt
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SOURCE = HERE.parent/'inputs'
ARMS = ['baseline','selected','full','fixed25','uniform_training','uniform_equal_budget','scalar']


def load(path):
    return json.loads(path.read_text())


def fp(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def close(a, b):
    np.testing.assert_allclose(a,b,rtol=4e-14,atol=2e-7)


def context_counts(frame):
    return frame.groupby('storm', sort=True).size().to_dict()


def metrics(frame, y, p):
    sq = np.square(p-y)
    storm_squares = [fsum(sq[ix])/len(ix) for ix in frame.groupby('storm',sort=True).indices.values()]
    return dict(claim_rmse=sqrt(fsum(sq)/len(sq)),storm_rmse=sqrt(fsum(storm_squares)/len(storm_squares)),
                absolute_gap=abs(fsum(y-p)),signed_gap=fsum(y-p),observed=fsum(y),predicted=fsum(p))


def main():
    statefile = HERE/'freeze.json'
    state = load(statefile)
    assert state['heldout_payments_opened'] is False and state['threshold_ft'] == 6.0
    for filename, expected in state['locked_files_sha256'].items():
        assert fp(PROJECT/filename) == expected, filename
    cols=['id','storm','split','baseline','surge_ft']
    dev = pd.read_parquet(SOURCE/'development.parquet', columns=[*cols,'observed'])
    train = dev[dev.split.eq('train')].reset_index(drop=True)
    val = dev[dev.split.eq('validation')].reset_index(drop=True)
    s = context_counts(train)
    events = train.loc[train.surge_ft >= 6.]
    numerator = fsum(float(r.baseline)*float(r.observed)/s[r.storm] for r in events.itertuples())
    denominator = fsum(float(r.baseline)**2/s[r.storm] for r in events.itertuples())
    raw = numerator/denominator if denominator else None
    m = min(2.,max(1.,raw)) if raw is not None else 1.
    if raw is None:
        assert state['raw_multiplier'] is None
    else:
        close(raw, state['raw_multiplier'])
    close(m, state['full_multiplier'])
    train_uniform = 1+(m-1)*fsum(events.baseline)/fsum(train.baseline)
    close(train_uniform, state['uniform_training_multiplier'])
    scalar = load(PROJECT/'section4_storm_modalities/models/run_01/model_freeze.json')['scalar']
    assert state['previous_scalar'] == scalar
    b = val.baseline.to_numpy()
    h = np.asarray([pd.notna(x) and x>=6. for x in val.surge_ft])
    y = val.observed.to_numpy()
    grid = pd.read_csv(HERE/'validation_grid.csv',float_precision='round_trip').set_index('weight',verify_integrity=True)
    feasible = []
    base = metrics(val, y, b)
    for w in [0., .25, .5, .75, 1.]:
        candidate = np.where(h,b*(1+w*(m-1)),b)
        results = metrics(val, y, candidate)
        for k,v in results.items():
            close(v,grid.at[w,k])
        passes = results['claim_rmse']<=base['claim_rmse'] and results['storm_rmse']<=base['storm_rmse']
        assert passes == bool(grid.at[w,'feasible'])
        if passes:
            feasible.append((results['absolute_gap'],w))
    selection = min(feasible)[1]
    assert state['selected_weight'] == selection
    checked = []
    for split in ('training','validation','test','later'):
        receipt = None
        if split == 'training':
            src=train
        elif split == 'validation':
            src=val
        else:
            # Read predictor columns only from feature-only files, without outcome evaluation.
            path=SOURCE/(split+'_features.parquet')
            src=pd.read_parquet(path,columns=cols)
            receipt=load(HERE/(split+'_forecast_receipt.json'))
            assert fp(path)==receipt['inputs_sha256'][str(path.relative_to(PROJECT))]
            assert receipt['feature_only'] and receipt['issued_utc']>=state['frozen_utc']
            assert set(src.storm).isdisjoint(state['fit_storms']+state['validation_storms'])
            assert fp(statefile)==receipt['freeze_sha256']
        file=HERE/(split+'_forecasts.parquet')
        if receipt:
            assert receipt['forecasts_sha256']==fp(file)
        issued=pd.read_parquet(file)
        assert src.id.is_unique and issued.id.is_unique and set(issued.id)==set(src.id)
        aligned=src.set_index('id').loc[issued.id]
        assert list(issued.storm)==list(aligned.storm)
        b=aligned.baseline.to_numpy()
        flag=np.asarray([False if pd.isna(x) else float(x)>=6 for x in aligned.surge_ft])
        assert len(flag)>0
        np.testing.assert_array_equal(issued.triggered,flag)
        np.testing.assert_array_equal(issued.surge_ft,aligned.surge_ft)
        per_panel_uniform = 1+(m-1)*fsum(b[flag])/fsum(b)
        expectations = {
            'baseline':b, 'selected':np.where(flag,b*(1+selection*(m-1)),b),
            'full':np.where(flag,b*m,b), 'fixed25':np.where(flag,b*1.25,b),
            'uniform_training':b*train_uniform, 'uniform_equal_budget':b*per_panel_uniform, 'scalar':b*scalar,
        }
        for arm, expected in expectations.items():
            close(issued[arm],expected)
        for arm in ['selected','full','fixed25']:
            np.testing.assert_array_equal(issued.loc[~flag,arm],b[~flag])
        close(fsum(issued.full),fsum(issued.uniform_equal_budget))
        if receipt:
            assert not {'y','observed','target'}&set(issued) and receipt['n_claims']==len(issued)
        checked.append(dict(partition=split,claims=len(issued),triggered=int(flag.sum()),storms=int(src.storm.nunique()),
                        equal_dollar_uniform=per_panel_uniform,forecast_columns_checked=len(expectations),file_sha256=fp(file)))
    report=dict(status='PASS',verified_utc=datetime.now(timezone.utc).isoformat(),
                method='Independent per-claim fsum and storm-equal reduction; held-out forecast verification used no outcomes.',
                full_multiplier=m,training_uniform=train_uniform,validation_blend=selection,
                input_freeze_sha256=fp(statefile),verification_code_sha256=fp(Path(__file__)),forecasts=checked)
    tmp=HERE/'verification.partial'
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(HERE/'verification.json')
    print('Validated 7 predictions per ID across',len(checked),'partitions.',flush=True)


if __name__=='__main__':
    main()
