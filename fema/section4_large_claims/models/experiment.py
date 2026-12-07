"""Fit a historical large-payment model and issue paired, feature-only 2025 forecasts."""
import argparse
import json
import sys
import tempfile
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PROJECT = STUDY.parent
sys.path.insert(0, str(PROJECT))

# Reuse exactly the source functions, thread settings and numerical types in the frozen model.
from section4_rainfall.models import experiment as original
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import GammaRegressor, LogisticRegression
from threadpoolctl import threadpool_limits

require = original.require
sha = original.sha
read_json = original.read_json
save_json = original.save_json
OLD = PROJECT / 'section4_rainfall/models/run_01'
OLD_FREEZE = '3885d144f9c450206a5761dd7cb1c18226d4619c677836023491f7754c7703d6'
OLD_META = PROJECT / 'section4_rainfall/claims/prepared'
FRESH = STUDY / 'claims/prepared'
META = ['id', 'asOfDate', 'dateOfLoss', 'loss_year', 'openDate', 'intake_valid', 'coverage_nominal',
        'policyCount', 'condominiumCoverageTypeCode', 'occupancy_group']
FEATURES = ['log_baseline', 'log1p_coverage_nominal', 'log_policy_count', 'policy_count_unavailable',
            'condo_U', 'condo_A', 'condo_H', 'condo_L', 'condo_unknown', 'coverage_unavailable',
            'occupancy_nonresidential']
WEIGHTS = (0.25, 0.5, 0.75, 1.0)


def verify_original():
    require(sha(OLD / 'model_freeze.json') == OLD_FREEZE, 'Original checkpoint freeze mismatch')
    freeze = read_json(OLD / 'model_freeze.json')
    require(freeze['source_code_sha256'] == original.code_digests(), 'Original source changed')
    for name, digest in freeze['model_and_development_files_sha256'].items():
        require(sha(OLD / name) == digest, 'Original asset differs: ' + name)
    return read_json(OLD / 'development_inputs.json')


def load_part(split, development):
    require(split in ('train', 'validation', 'fresh'), 'Unsupported split')
    fresh = split == 'fresh'
    matrix_dir = FRESH if fresh else original.MATRICES
    meta_path = (FRESH if fresh else OLD_META) / f'metadata_{split}.parquet'
    paths = {p.name: p for p in [meta_path, *[matrix_dir / f'{prefix}_{split}.npy'
             for prefix in ('id', 'X', 'X_classical')]]}
    if fresh:
        manifest = read_json(FRESH / 'fresh_manifest.json')
        require(manifest['loss_year'] == 2025 and manifest['source_snapshot'].startswith('2026-11-16'),
                'Unexpected fresh claims vintage or period')
        require(read_json(FRESH / 'feature_checks.json')['status'] == 'PASS', 'Fresh QA missing')
        expected = manifest['input_sha256']
    else:
        paths[f'y_{split}.npy'] = matrix_dir / f'y_{split}.npy'
        expected = development['input_sha256'][split]
    digests = {name: sha(path) for name, path in paths.items()}
    for name, digest in digests.items():
        require(expected[name] == digest, 'Original data identity differs: ' + name)
    ids = np.load(paths[f'id_{split}.npy'], allow_pickle=False)
    require(ids.ndim == 1 and pd.Index(ids).is_unique, 'Invalid claim ID sequence')
    meta = original.ordered(pd.read_parquet(meta_path, columns=META), ids, split)
    dates = pd.to_datetime(meta.dateOfLoss)
    open_dates = pd.to_datetime(meta.openDate)
    asof = pd.to_datetime(meta.asOfDate)
    require(asof.eq(pd.Timestamp('2026-11-16')).all(), 'Unexpected claim vintage')
    require(np.array_equal(dates.dt.year, meta.loss_year), 'Loss date/year disagreement')
    periods = {'train': (2000, 2018), 'validation': (2019, 2020), 'fresh': (2025, 2025)}
    require(meta.loss_year.between(*periods[split]).all(), 'Out-of-period loss record')
    valid = open_dates.notna() & dates.notna() & open_dates.ge(dates) & open_dates.le(asof)
    require(meta.intake_valid.dtype == bool and np.array_equal(valid, meta.intake_valid), 'Invalid intake flags')
    cutoff = {'train': '2019-01-01', 'validation': '2024-01-01'}.get(split)
    mask = valid & open_dates.lt(pd.Timestamp(cutoff)) if cutoff else valid
    mask = mask.to_numpy(bool)
    require(mask.any(), 'Empty analytical cohort')
    part = {'ids': ids[mask], 'meta': meta.loc[mask].reset_index(drop=True), 'source_sha256': digests}
    yy = part['meta'].dateOfLoss
    oo = part['meta'].openDate
    part['cohort'] = {'positive_paid_records': len(ids), 'intake_valid': int(valid.sum()),
                      'analytic_rows': int(mask.sum()), 'invalid_intake': int((~valid).sum()),
                      'late_intake_exclusions': int(valid.sum() - mask.sum()),
                      'min_loss_date': str(min(yy).date()), 'max_loss_date': str(max(yy).date()),
                      'min_opening_date': str(min(oo).date()), 'max_opening_date': str(max(oo).date())}
    for prefix, key, width, dtype in [('X', 'X', 115, np.float32), ('X_classical', 'classical', 108, float)]:
        x = np.load(paths[f'{prefix}_{split}.npy'], mmap_mode='r', allow_pickle=False)
        require(x.shape == (len(ids), width) and np.isfinite(x).all(), 'Invalid released ' + key)
        part[key] = np.ascontiguousarray(x[mask], dtype=dtype)
    if not fresh:
        y = np.load(paths[f'y_{split}.npy'], allow_pickle=False)
        require(y.shape == ids.shape and np.isfinite(y).all() and (y > 0.).all(), 'Invalid historical payments')
        part['y'] = y[mask]
    return part


def load_baseline():
    params = read_json(OLD / 'parameters.json')['none']
    require(params['rain']['active'] == [], 'Frozen baseline uses weather')
    net = original.Hybrid(params['hybrid']['width'])
    weights = torch.load(OLD / 'none_hybrid.pt', map_location='cpu', weights_only=True)
    net.load_state_dict(weights)
    net.eval()
    return params, joblib.load(OLD / 'none_gamma.joblib'), net


def predict_baseline(part, development, baseline):
    params, gamma, net = baseline
    original.replace_coverage(part, development['coverage_transform'])
    original.pin_to_training_support(part, development['base_common_training_support'])
    xc, xn, _ = original.inputs(part, params['rain'])
    offset = original.gamma_predict(gamma, xc, params['target_scale'])
    pred = original.neural_predict(net, xn, offset)
    require(np.isfinite(pred).all() and (pred > 0.).all(), 'Bad baseline forecast')
    return offset, pred


def replay_prior_validation(val, development, baseline):
    ids = np.load(OLD / 'common_validation_ids.npy', allow_pickle=False)
    ix = pd.Index(val['ids']).get_indexer(ids)
    require((ix >= 0).all() and len(ids) == 4817, 'Missing original replay case')
    subset = {'ids': ids, 'meta': val['meta'].iloc[ix].reset_index(drop=True),
              'X': val['X'][ix].copy(), 'classical': val['classical'][ix].copy()}
    original_gamma, original_hybrid = predict_baseline(subset, development, baseline)
    ref = pd.read_parquet(OLD / 'validation_predictions.parquet', columns=['id', 'gamma_none', 'hybrid_none'])
    np.testing.assert_array_equal(ids, ref.id.to_numpy())
    for forecast, col in [(original_gamma, 'gamma_none'), (original_hybrid, 'hybrid_none')]:
        require(forecast.dtype == ref[col].dtype and forecast.tobytes() == ref[col].to_numpy().tobytes(),
                'Original validation forecasts are not bit-for-bit identical for ' + col)
    return {'status': 'PASS', 'bitwise_identical': True, 'original_validation_rows': len(ids),
            'max_abs_diff_gamma': 0.0, 'max_abs_diff_hybrid': 0.0, 'original_freeze_sha256': OLD_FREEZE}


def tail_features(part, baseline, transform=None):
    raw = original.policy_features(part, baseline)
    occupancy = part['meta'].occupancy_group.astype('string').fillna('').str.strip().str.lower()
    if transform is None:
        require(occupancy.value_counts().index[0] == 'residential', 'Occupancy reference unsupported')
    raw = np.column_stack((raw, ~np.isfinite(raw[:, 1]), occupancy.eq('nonresidential').to_numpy(dtype=float)))
    x, transform = original.adjust_matrix(raw, np.empty((len(raw), 0)), transform)
    return x[:, 1:], transform  # Each statistical component supplies its own unpenalized intercept.


def gamma_fit(x, y):
    scale = float(y.mean())
    fit = GammaRegressor(alpha=0.1, max_iter=1000, tol=1e-9, solver='lbfgs')
    return fit.fit(x, y / scale), scale


def fit_components(part, baseline):
    y = part['y']
    u = float(np.quantile(y, 0.95, method='linear'))
    hit = y > u
    x, transform = tail_features(part, baseline)
    risk = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, tol=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        risk.fit(x, hit)
        body, body_scale = gamma_fit(x, np.minimum(y, u))
        tail_active = np.flatnonzero(np.ptp(x[hit], axis=0) > 1e-12)
        excess, excess_scale = gamma_fit(x[hit][:, tail_active], y[hit] - u)
    p = risk.predict_proba(x)[:, 1]
    gate = float(np.quantile(p, 0.8, method='linear'))
    require(0.0 < gate < 1.0, 'Invalid historical risk gate')
    return {'transform': transform, 'threshold': u, 'risk_gate': gate, 'risk': risk, 'body': body,
            'body_scale': body_scale, 'excess': excess, 'excess_scale': excess_scale,
            'excess_active': tail_active, 'train_exceedances': int(hit.sum()),
            'train_high_risk': int((p >= gate).sum())}


def conditional_forecasts(part, baseline, fit):
    x, _ = tail_features(part, baseline, fit['transform'])
    p = fit['risk'].predict_proba(x)[:, 1]
    body = np.minimum(fit['threshold'], fit['body_scale'] * fit['body'].predict(x))
    excess = fit['excess_scale'] * fit['excess'].predict(x[:, fit['excess_active']])
    mean = body + p * excess
    high = p >= fit['risk_gate']
    diff = np.where(high, np.maximum(0., mean - baseline), 0.)
    for val in (p, body, excess, mean, diff):
        require(np.isfinite(val).all(), 'Nonfinite tail component')
    require(((p >= 0) & (p <= 1)).all() and (body > 0).all() and (excess > 0).all()
            and (body <= fit['threshold']).all(), 'Invalid conditional tail estimates')
    return pd.DataFrame({'id': part['ids'], 'baseline': baseline, 'tail_probability': p, 'excess_mean': excess,
                         'capped_mean': body, 'tail_mean': mean, 'high_risk': high, 'increment': diff})


def scores(y, prediction):
    gap = float(y.sum() - prediction.sum())
    return {'rmse': float(np.sqrt(np.mean((y - prediction)**2))), 'mae': float(np.mean(abs(y - prediction))),
            'observed_dollars': float(y.sum()), 'predicted_dollars': float(prediction.sum()),
            'shortfall': gap, 'abs_gap': abs(gap), 'aggregate_ratio': float(prediction.sum() / y.sum())}


def select(y, frame):
    baseline = frame.baseline.to_numpy()
    increment = frame.increment.to_numpy()
    grid = [{'weight': w, **scores(y, baseline + w * increment)} for w in (0., *WEIGHTS)]
    base = grid[0]
    ok = [row for row in grid[1:] if row['rmse'] <= base['rmse']]
    if ok:
        selected = min(ok, key=lambda row: (row['abs_gap'], row['rmse'], row['weight']))
    else:
        selected = min(grid[1:], key=lambda row: (row['rmse'], row['weight']))
    return selected, grid, bool(ok), selected['rmse'] <= base['rmse'] and selected['abs_gap'] < base['abs_gap']


def code_digests():
    paths = [Path(__file__).resolve(), HERE / 'design.json', STUDY / 'protocol.json']
    return {str(p.relative_to(PROJECT)): sha(p) for p in paths}


def fit_run(stage):
    design_sha = code_digests()
    dev = verify_original()
    train = load_part('train', dev)
    val = load_part('validation', dev)
    require(np.intersect1d(train['ids'], val['ids']).size == 0, 'Historical ID overlap')
    fixed = load_baseline()
    replay = replay_prior_validation(val, dev, fixed)
    print('Bitwise baseline and Gamma replay passed on original 4,817 claims', flush=True)
    _, tb = predict_baseline(train, dev, fixed)
    _, vb = predict_baseline(val, dev, fixed)
    fit = fit_components(train, tb)
    frame = conditional_forecasts(val, vb, fit)
    chosen, grid, qualifies, both = select(val['y'], frame)
    w = chosen['weight']
    frame['adjusted'] = frame.baseline + w * frame.increment
    frame['observed'] = val['y']
    frame.to_parquet(stage / 'validation_predictions.parquet', index=False)
    pd.DataFrame(grid).to_csv(stage / 'validation_grid.csv', index=False)
    np.save(stage / 'training_ids.npy', train['ids'], allow_pickle=False)
    joblib.dump(fit, stage / 'tail_components.joblib')
    active_names = [FEATURES[i] for i in fit['transform']['active']]
    estimates = {'transform': fit['transform'], 'active': active_names,
                 'dropped_training_constants': [n for n in FEATURES if n not in active_names],
                 'excess_active': [active_names[i] for i in fit['excess_active']],
                 'capped_scale': fit['body_scale'], 'excess_scale': fit['excess_scale']}
    for key in ['risk', 'body', 'excess']:
        model = fit[key]
        estimates[key] = {'coef': model.coef_.ravel().tolist(), 'intercept': float(np.asarray(model.intercept_).item()),
                          'iterations': int(np.asarray(model.n_iter_).item())}
    save_json(stage / 'tail_parameters.json', estimates)
    reloaded = conditional_forecasts(val, vb, joblib.load(stage / 'tail_components.joblib'))
    reloaded['adjusted'] = reloaded.baseline + w * reloaded.increment
    reloaded['observed'] = val['y']
    require(frame.equals(reloaded) and frame.equals(pd.read_parquet(stage / 'validation_predictions.parquet')),
            'Reloaded tail components differ on validation')
    replay.update(validation_component_replay_rows=len(frame), model_and_parquet_replay_exact=True,
                  validation_rows_raised=int((frame.adjusted > frame.baseline).sum()))
    save_json(stage / 'validation_replay.json', replay)
    require(design_sha == code_digests(), 'Study design or implementation changed during training')
    files = {f.name: sha(f) for f in sorted(stage.iterdir()) if f.is_file()}
    freeze = {'frozen_utc': original.now(), 'threshold_2025usd': fit['threshold'], 'selected_weight': w,
              'risk_gate_threshold': fit['risk_gate'], 'qualifying_validation_weight_exists': qualifies,
              'both_validation_aims_met': both, 'validation_baseline': grid[0], 'validation_adjusted': chosen,
              'validation_high_risk': int(frame.high_risk.sum()), 'validation_raised': replay['validation_rows_raised'],
              'training_high_risk': fit['train_high_risk'], 'training_tail_count': fit['train_exceedances'],
              'cohorts': {'train': train['cohort'], 'validation': val['cohort']},
              'source_sha256': {'train': train['source_sha256'], 'validation': val['source_sha256']},
              'code_sha256': design_sha, 'prior_model_freeze_sha256': OLD_FREEZE, 'files_sha256': files,
              'numpy': np.__version__, 'pandas': pd.__version__, 'torch': str(torch.__version__),
              'sklearn': sklearn.__version__, 'fresh_outcomes_accessed': False}
    save_json(stage / 'model_freeze.json', freeze)
    print(json.dumps({k: freeze[k] for k in ['threshold_2025usd', 'risk_gate_threshold', 'selected_weight',
                    'both_validation_aims_met', 'validation_baseline', 'validation_adjusted', 'cohorts']}), flush=True)


def freeze_check(run):
    freeze = read_json(run / 'model_freeze.json')
    require(freeze['prior_model_freeze_sha256'] == OLD_FREEZE and freeze['code_sha256'] == code_digests(),
            'Frozen source changed')
    for name, digest in freeze['files_sha256'].items():
        require(sha(run / name) == digest, 'Frozen component changed: ' + name)
    replay = read_json(run / 'validation_replay.json')
    require(replay['bitwise_identical'] and replay['model_and_parquet_replay_exact'], 'Replay required')
    return freeze


def fresh_run(run):
    require(not (run / 'fresh_predictions.parquet').exists() and not (run / 'fresh_receipt.json').exists(),
            'Fresh predictions from this run already exist')
    freeze = freeze_check(run)
    history = verify_original()
    part = load_part('fresh', history)
    for prior in [np.load(run / 'training_ids.npy', allow_pickle=False),
                  pd.read_parquet(run / 'validation_predictions.parquet', columns=['id']).id.to_numpy()]:
        require(np.intersect1d(part['ids'], prior).size == 0, 'Fresh IDs overlap development')
    _, b = predict_baseline(part, history, load_baseline())
    frame = conditional_forecasts(part, b, joblib.load(run / 'tail_components.joblib'))
    frame['adjusted'] = frame.baseline + freeze['selected_weight'] * frame.increment
    require((frame.adjusted >= frame.baseline).all() and np.isfinite(frame.adjusted).all(),
            'Invalid adjusted forecasts')
    with tempfile.TemporaryDirectory(dir=run.parent) as temp:
        tmp = Path(temp)
        forecast_file = tmp / 'fresh_predictions.parquet'
        frame.to_parquet(forecast_file, index=False)
        require(pd.read_parquet(forecast_file).equals(frame), 'Fresh parquet verification failed')
        receipt = {'created_utc': original.now(), 'predictions_sha256': sha(forecast_file),
                   'model_freeze_sha256': sha(run / 'model_freeze.json'),
                   'replay_sha256': sha(run / 'validation_replay.json'), 'feature_only': True,
                   'cohort': part['cohort'], 'columns': frame.columns.tolist(),
                   'feature_files_sha256': part['source_sha256'], 'feature_manifest_sha256': sha(FRESH / 'fresh_manifest.json'),
                   'feature_checks_sha256': sha(FRESH / 'feature_checks.json'),
                   'high_risk_rows': int(frame.high_risk.sum()), 'raised_rows': int((frame.increment > 0).sum())}
        save_json(tmp / 'fresh_receipt.json', receipt)
        forecast_file.rename(run / forecast_file.name)
        (tmp / 'fresh_receipt.json').rename(run / 'fresh_receipt.json')
    print('Fresh forecasts published', receipt['predictions_sha256'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['fit', 'predict-fresh'])
    parser.add_argument('--run', type=Path, default=HERE / 'run_01')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        if args.action == 'fit':
            require(not args.run.exists(), 'Refusing to replace a prior model run')
            with tempfile.TemporaryDirectory(dir=HERE) as temp:
                stage = Path(temp) / 'run'
                stage.mkdir()
                fit_run(stage)
                stage.rename(args.run)
        else:
            fresh_run(args.run)
