"""Verify the development record and commit the model and diagnostic choices before scoring."""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from section3.benchmark_diagnostics import calibration_edges
from section3.final_comparison import validate_neural
from section3.release_contract import sha
from section4.train import args


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_selection(out, cfg):
    fits = read(out/'fit_results.json')
    winner = read(out/'selected.json')
    search = [r for r in fits if r['role'] == 'selection']
    grid = {(tuple(c['hidden']), c['dropout'], c['learning_rate']) for c in cfg['candidates']}
    expected_grid = {(widths,drop,lr) for widths in [(10,10),(64,32)] for drop in (0.,.15) for lr in (.0003,.001)}
    require(grid==expected_grid and cfg['batch_size']==256 and cfg['weight_decay']==0 and cfg['patience']==12 and cfg['n_epochs_max']==150, 'Prefit protocol differs from the eight-candidate contract')
    require([(r['candidate_id'], r['seed']) for r in search] == [(c['candidate_id'], 42) for c in cfg['candidates']] and len(search) == 8, 'Incomplete selection grid')
    selected = min((r for r in search if r['status'] == 'eligible'), key=lambda r: (r['best_validation_rmse'], r['parameter_count'], r['candidate_id']))
    require((winner['candidate_id'],winner['seed']) == (selected['candidate_id'],42), 'Incorrect winner')
    require(sha(out/'winner.pt') == sha(out/selected['model_path']) == winner['checkpoint_sha256'], 'Checkpoint identity changed')
    sensitivity = [r for r in fits if r['role'] == 'sensitivity']
    require([(r['candidate_id'],r['seed']) for r in sensitivity] == [(winner['candidate_id'],43),(winner['candidate_id'],44)] and len(fits)==10, 'Sensitivity assignments differ from plan')
    hist = pd.read_csv(out/'learning_history.csv',float_precision='round_trip')
    for fit in fits:
        if fit['status'] != 'eligible':
            require(bool(fit['failure_reason']), 'Missing fit failure reason')
            continue
        h = hist[(hist.candidate_id == fit['candidate_id']) & (hist.seed == fit['seed'])]
        np.testing.assert_array_equal(h.epoch, np.arange(1, fit['epochs']+1))
        require(h.train_rows.eq(98832).all() and np.isfinite(h.validation_rmse).all(), 'Incomplete development epoch')
        best_index = h.validation_rmse.idxmin()
        require(h.loc[best_index,'epoch'] == fit['best_epoch'] and h.loc[best_index,'validation_rmse'] == fit['best_validation_rmse'], 'Best epoch or RMSE differs from history')
        values = h.validation_rmse.to_numpy()
        best_epoch = np.maximum.accumulate(np.where(np.r_[True, np.diff(np.minimum.accumulate(values))<0], h.epoch, 0))
        np.testing.assert_array_equal(best_epoch,h.best_epoch_so_far)
        since_best = h.epoch.to_numpy() - best_epoch
        require(np.all(since_best[:-1] < cfg['patience']) and (since_best[-1] == cfg['patience'] or len(h) == cfg['n_epochs_max']), 'Stopping rule mismatch')
        require(sha(out/fit['model_path']) == fit['checkpoint_sha256'], 'Candidate checkpoint changed')
    return winner


def interval_rows(edges):
    return [dict(lower_inclusive=float(lo) if np.isfinite(lo) else None, upper_exclusive=float(hi) if np.isfinite(hi) else None) for lo,hi in zip(edges[:-1],edges[1:])]


def freeze(root, bench, out):
    dest = out/'neural_freeze.json'
    if dest.exists() or (out/'final').exists() or (out/'predictions/test.parquet').exists():
        raise FileExistsError('The freeze must precede any test scoring in this run')
    cfg = read(out/'neural_config.json')
    pre = read(out/'preflight.json')
    benchmark = read(bench/'benchmark_freeze.json')
    require(pre['status'] == 'PASS' and sha(bench/'benchmark_freeze.json') == pre['benchmark_freeze_sha256'], 'Preflight or benchmark binding invalid')
    require(sha(PROJECT/'section4/neural.py') == cfg['source_sha256'], 'Training source changed after initialization')
    winner = verify_selection(out, cfg)
    require(sha(out/'neural_config.json') == winner['config_sha256'], 'Prefit configuration changed')
    require(winner['target_scale'] == cfg['target_scale'] == np.load(root/'data/processed/y_train.npy').mean(dtype=np.float64), 'Training target scale mismatch')
    subprocess.run([sys.executable, str(PROJECT/'section4/neural.py'), 'replay','--release-root',str(root),'--run',str(out)],check=True)
    replay = read(out/'validation_replay.json')
    require(replay['status']=='PASS' and replay['n']==7805 and replay['model_sha256']==sha(out/'winner.pt'), 'Independent checkpoint replay failed')
    paired = pd.read_parquet(out/'validation_benchmarks.parquet')
    mlp = pd.read_parquet(out/'predictions/validation.parquet')
    np.testing.assert_array_equal(paired.id, mlp.id)
    np.testing.assert_array_equal(mlp.id, np.load(root/'data/processed/id_validation.npy'))
    np.testing.assert_array_equal(paired.observed, mlp.observed)
    np.testing.assert_array_equal(mlp.prediction, np.maximum(mlp.raw_prediction,0))
    require(mlp.id.is_unique and np.isfinite(mlp.raw_prediction).all(), 'Invalid validation forecast vector')
    paired['MLP_raw'] = mlp.raw_prediction
    paired['MLP'] = mlp.prediction
    paired.to_parquet(out/'validation_paired.parquet',index=False)
    train = pd.read_parquet(out/'predictions/train.parquet')
    np.testing.assert_array_equal(train.id, np.load(root/'data/processed/id_train.npy'))
    np.testing.assert_array_equal(train.observed, np.load(root/'data/processed/y_train.npy'))
    edges = {'MLP': interval_rows(calibration_edges(train.prediction))}
    bins = pd.read_csv(bench/'results/calibration_bins.csv',float_precision='round_trip')
    for k, model in [('B1','OLS'),('B3','Gamma')]:
        group=bins[bins.family==k].sort_values('bin')
        np.testing.assert_array_equal(group.lower_inclusive.iloc[1:],group.upper_exclusive.iloc[:-1])
        edges[model]=interval_rows(np.r_[group.lower_inclusive.iloc[0],group.upper_exclusive])
    thresholds = read(bench/'results/tail_thresholds.json')
    np.testing.assert_array_equal(np.quantile(train.observed,[.9,.99],method='linear'),[thresholds['p90'],thresholds['p99']])
    sums={path:checksum for checksum,path in (line.split('  ',1) for line in (root/'SHA256SUMS').read_text().splitlines())}
    def reference(split):
        name=f'data/processed/id_{split}.npy'
        return {'path':name,'sha256':sums[name]}
    dev_files=['neural_config.json','learning_history.csv','fit_results.json','selected.json','seed_sensitivity.csv','validation_paired.parquet','validation_replay.json','predictions/train.parquet','predictions/validation.parquet','preflight.json','verification/prefreeze_tests.txt']
    code=['section4/final_evaluation.py','section3/final_comparison.py','section3/benchmark_models.py','section3/data_access.py','section3/release_contract.py','section3/benchmark_diagnostics.py','section4/neural.py','section4/freeze.py','section4/preflight.py','section4/train.py','section4/predict_test.py','section4/test_neural.py','section4/test_final_evaluation.py']
    test_log = (out/dev_files[-1]).read_text().splitlines()
    require(test_log.count('OK') == 2 and any('test_one_outcome_read_for_three_models_and_repeat_publication' in line for line in test_log), 'Passing Section 3 and Section 4 fixture runs are required before scoring')
    cut_hashes={p:sha(bench/'results'/p) for p in ['tail_thresholds.json','calibration_bins.csv']}
    doc=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),fit_partition='train',selection_partition='validation',test_evaluated=False,neural_columns=115,release_sha256=pre['release_sha256'],benchmark_freeze_sha256=pre['benchmark_freeze_sha256'],receipt_sha256=pre['receipt_sha256'],
        model_path='winner.pt',model_sha256=sha(out/'winner.pt'),selected_candidate_id=winner['candidate_id'],selected_checkpoint_epoch=winner['best_epoch'],architecture={'input':115,'hidden':winner['hidden'],'activation':'ReLU','dropout_after_each_hidden':winner['dropout'],'output':'one linear scalar'},
        hyperparameters={**{k:cfg[k] for k in ['optimizer','adam_betas','adam_eps','weight_decay','batch_size','patience','n_epochs_max','loss']}, **{k:winner[k] for k in ['learning_rate','hidden','dropout']}},seed_policy=cfg['seeds'],stopping_procedure=cfg['epoch_selection'],selection_decision=cfg['selection'],target_scale=cfg['target_scale'],unit='2025 USD',projection=cfg['projection'],training_seconds=winner['fit_seconds'],search_seconds=winner['search_seconds'],parameter_count=winner['parameter_count'],validation_metrics=winner['validation_metrics'],
        ordered_neural_features=benchmark['ordered_neural_features'],ordered_classical_features=benchmark['ordered_classical_features'],schema_hashes=pre['schema_hashes'],release_file_manifest_sha256=sha(root/'SHA256SUMS'),test_feature_sha256=sums['data/processed/X_test.npy'],ordered_id_references={s:reference(s) for s in ('train','validation','test')},benchmark_model_sha256={k:benchmark['models'][k]['sha256'] for k in ('B1','B3')},
        tail_thresholds=thresholds,calibration_edges=edges,benchmark_cut_hashes=cut_hashes,development_file_sha256={p:sha(out/p) for p in dev_files},scoring_code_sha256={p:sha(PROJECT/p) for p in code},validation_replay=replay)
    validate_neural(doc,benchmark,pre['benchmark_freeze_sha256'],dest)
    with dest.open('x') as stream:
        json.dump(doc,stream,allow_nan=False,indent=2);stream.write('\n')
    print('Frozen',winner['candidate_id'],'seed 42, epoch',winner['best_epoch'],'manifest SHA-256',sha(dest),flush=True)


if __name__ == '__main__':
    options = args()
    freeze(options.release_root,options.benchmark_run,options.run)
