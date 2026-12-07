"""Exploratory Gamma-residual neural experiment on training and validation claims."""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
BENCH = PROJECT/'section3/runs/benchmark_01'
RELEASE = PROJECT/'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts'
MLP = PROJECT/'section4/runs/neural_01'


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def development():
    inventory = read(BENCH/'verification/run_files_sha256.json')
    bench = read(BENCH/'benchmark_freeze.json')
    info = bench['models']['B3']
    check(bench['overall_candidate_id'] == 'B3-04' and info['parameters']['alpha'] == 1, 'Gamma identity')
    check(digest(BENCH/info['path']) == info['sha256'], 'Frozen benchmark checksum')
    checksum = {path:value for value,path in (line.split('  ',1) for line in (RELEASE/'SHA256SUMS').read_text().splitlines())}
    model = joblib.load(BENCH/info['path'])
    parts = {}
    for split, count in [('train',98832), ('validation',7805)]:
        data = {}
        for kind in ('id', 'X', 'X_classical', 'y'):
            key = f'data/processed/{kind}_{split}.npy'
            check(digest(RELEASE/key) == checksum[key], 'Data digest '+key)
            data[kind] = np.load(RELEASE/key, allow_pickle=False)
        check(data['X'].shape == (count,115) and data['X_classical'].shape == (count,108), 'Feature shape')
        y = data['y']
        check(len(np.unique(data['id'])) == count and np.isfinite(y).all() and (y>0).all(), 'Development cohort invalid')
        key = 'predictions/'+split+'.parquet'
        check(digest(BENCH/key) == inventory[key], 'Saved benchmark forecasts changed')
        prior = pd.read_parquet(BENCH/key, filters=[('family', '=', 'B3')])
        np.testing.assert_array_equal(data['id'], prior.id)
        np.testing.assert_array_equal(y, prior.observed)
        anchor = prior.raw_prediction.to_numpy().copy()
        np.testing.assert_allclose(model.predict_raw(data['X_classical']), anchor, rtol=1e-10, atol=1e-6)
        check((anchor>0).all() and np.isfinite(anchor).all(), 'Gamma predictions must be positive and finite')
        parts[split] = (torch.from_numpy(data['X']),y,anchor,data['id'])
    check(not np.intersect1d(parts['train'][-1],parts['validation'][-1]).size, 'Overlap between splits')
    return parts


class Correction(nn.Module):
    def __init__(self, hidden, bound):
        super().__init__()
        self.hidden = nn.Linear(115, hidden)
        self.output = nn.Linear(hidden, 1)
        self.bound = bound
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        return self.bound * self.output(self.hidden(x).tanh()).squeeze(1).tanh()


def predict(model, x, anchor):
    model.eval()
    with torch.inference_mode():
        log_factor = model(x).numpy().astype(np.float64)
    return anchor * np.exp(log_factor)


def metrics(y, pred):
    err = pred-y
    return dict(rmse=float(np.sqrt(np.mean(err**2))), mae=float(np.abs(err).mean()),
                mean_signed_error=float(err.mean()), predicted_to_observed=float(pred.sum()/y.sum()))


def fit(parts, design, objective, seed, out, history):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Correction(design['hidden'], design['log_correction_bound'])
    opt = torch.optim.Adam(model.parameters(), lr=design['learning_rate'])
    x, y, anchor, _ = parts['train']
    vx, vy, va, ids = parts['validation']
    scale = y.mean()
    # Keep the exact frozen Gamma output in float64 for evaluation, including step zero.
    y_scaled = torch.as_tensor(y/scale, dtype=torch.float32)
    anchor_scaled = torch.as_tensor(anchor/scale, dtype=torch.float32)
    steps_per_epoch = math.ceil(len(y)/design['batch_size'])
    best_step = 0
    best_rmse = math.inf
    total_steps = 0
    start = time.monotonic()
    stem = f'{objective}_seed{seed}'
    path = out/(stem+'.pt')

    def checkpoint(epoch):
        nonlocal best_step,best_rmse
        pred = predict(model, vx, va)
        check(np.isfinite(pred).all() and (pred>0).all(), 'Invalid validation forecasts')
        vals = metrics(vy, pred)
        if total_steps == 0:
            np.testing.assert_array_equal(pred, va)
        if vals['rmse'] < best_rmse:
            best_rmse, best_step = vals['rmse'], total_steps
            torch.save({'state_dict': model.state_dict(), 'step': total_steps, 'seed': seed,
                        'objective': objective,'design_sha256':digest(HERE/'design.json')}, path)
        history.append(dict(seed=seed,objective=objective,step=total_steps,epoch_fraction=epoch,**vals))

    checkpoint(0.)
    for epoch in range(1,design['epochs_max']+1):
        model.train()
        for indices in torch.randperm(len(y), generator=gen).split(design['batch_size']):
            delta = model(x[indices])
            mu = anchor_scaled[indices] * delta.exp()
            if objective == 'scaled_dollar_mse':
                loss = (y_scaled[indices] - mu).square().mean()
            else:
                ratio = y_scaled[indices]/mu
                loss = 2*(ratio-ratio.log()-1).mean()
            loss = loss + design['penalty_mean_squared_log_correction']*delta.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_steps += 1
            if epoch == 1 and total_steps in (8,16,32,64,128):
                checkpoint(total_steps/steps_per_epoch)
                model.train()
        checkpoint(float(epoch))
        if total_steps-best_step >= steps_per_epoch*design['patience_complete_epochs']:
            break
    saved = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(saved['state_dict'])
    validation = predict(model,vx,va)
    values = metrics(vy,validation)
    check(values['rmse']==best_rmse and saved['step']==best_step,'Checkpoint replay mismatch')
    result = dict(objective=objective,seed=seed,best_step=best_step,best_epoch_fraction=best_step/steps_per_epoch,
                  epochs_run=epoch,parameter_count=sum(p.numel() for p in model.parameters()),
                  fit_seconds=time.monotonic()-start,checkpoint=path.name,checkpoint_sha256=digest(path),**values)
    pd.DataFrame({'id':ids,'raw_prediction':validation,'prediction':validation}).to_parquet(out/(stem+'_validation.parquet'),index=False)
    print(stem,'step',best_step,'validation RMSE',round(best_rmse,2),flush=True)
    return result


def run(out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=False)
    design = read(HERE/'design.json')
    shutil.copyfile(HERE/'design.json',out/'design.json')
    write(out/'prefit_identity.json',dict(design_sha256=digest(HERE/'design.json'),code_sha256=digest(Path(__file__)),
          torch_version=str(torch.__version__),torch_threads=torch.get_num_threads(),numpy_version=np.__version__,
          benchmark_freeze_sha256=digest(BENCH/'benchmark_freeze.json'),split_scope=['train','validation']))
    parts = development()
    vx,vy,va,ids = parts['validation']
    original = pd.read_parquet(MLP/'validation_paired.parquet')
    np.testing.assert_array_equal(ids,original.id)
    np.testing.assert_array_equal(vy,original.observed)
    np.testing.assert_allclose(va,original.Gamma,rtol=1e-10,atol=1e-6)
    baseline = {name:metrics(vy, original[name].to_numpy()) for name in ('Gamma','MLP','OLS')}
    history, rows = [], []
    for objective in design['objectives_in_tie_order']:
        rows.append(fit(parts,design,objective,42,out,history))
    winner = min(rows,key=lambda r:r['rmse'])
    for seed in design['sensitivity_seeds']:
        rows.append(fit(parts,design,winner['objective'],seed,out,history))
    pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)
    outpair = original[['id','loss_year','occupancy_group','observed','Gamma','MLP','OLS']].copy()
    pred = pd.read_parquet(out/(Path(winner['checkpoint']).stem+'_validation.parquet'))
    np.testing.assert_array_equal(outpair.id,pred.id)
    outpair['residual_nn'] = pred.prediction
    outpair.to_parquet(out/'validation_paired.parquet',index=False)
    report = dict(scope='Exploratory development validation, 2019–2020', selected_seed42=winner,baselines=baseline,
                  gamma_minus_selected_rmse=baseline['Gamma']['rmse']-winner['rmse'],
                  original_mlp_minus_selected_rmse=baseline['MLP']['rmse']-winner['rmse'],
                  sensitivity=[r for r in rows if r['objective']==winner['objective']],
                  selected_predictions_sha256=digest(out/'validation_paired.parquet'),
                  limitations='The same validation claims select checkpoints and summarize improvement. A retained step zero gives exactly Gamma. Independent future-year performance remains unmeasured.')
    write(out/'results.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True,help='New run directory')
    run(parser.parse_args().out.resolve())
