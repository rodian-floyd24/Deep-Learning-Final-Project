"""Publish one joint OLS, Gamma and MLP test evaluation under the Section 3 lock."""
import argparse
import math
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor, LinearRegression
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from section3 import final_comparison as s3
from section3.benchmark_models import project, write_csv
from section3.data_access import read_partition
from section3.release_contract import sha, write_json

SCORING_FILES = ('section4/final_evaluation.py', 'section3/final_comparison.py',
                 'section3/benchmark_models.py', 'section3/data_access.py', 'section3/release_contract.py',
                 'section4/neural.py')
FORECAST_COLUMNS = ['id', 'raw_prediction', 'prediction']
METADATA = ['id', 'split', 'loss_year', 'occupancy_group']


def prepare_forecasts(run, ids):
    """Bind the complete neural forecast and provide the Section 3 two-column input."""
    source = run / 'predictions/test.parquet'
    digest = sha(source)
    full = pd.read_parquet(source)
    s3.require(full.columns.tolist() == FORECAST_COLUMNS, 'Unexpected neural forecast columns')
    reduced = full[['id', 'raw_prediction']]
    raw = s3.validate_predictions(reduced, ids)
    s3.require(pd.api.types.is_numeric_dtype(full.prediction) and
               not pd.api.types.is_bool_dtype(full.prediction) and
               np.array_equal(full.prediction, project(raw)), 'Neural dollar projection mismatch')
    s3.verify_digest(source, digest)
    target = source.with_name('test_section3_input.parquet')
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.parquet') as temporary:
            reduced.to_parquet(temporary.name, index=False)
            try:
                os.link(temporary.name, target)
            except FileExistsError:
                pass  # A concurrent invocation completed its projection first.
    s3.require(pd.read_parquet(target).equals(reduced), 'Section 3 forecast projection differs from the bound file')
    return target, digest


def check_feature_rows(root, ids, bench):
    """Establish that both released feature matrices describe the same rows and encoded values."""
    data = root / 'data/processed'
    neural = np.load(data / 'X_test.npy', allow_pickle=False, mmap_mode='r')
    classical = np.load(data / 'X_classical_test.npy', allow_pickle=False, mmap_mode='r')
    big, small = bench['ordered_neural_features'], bench['ordered_classical_features']
    columns = [big.index(feature) for feature in small]
    s3.require(len(set(big)) == len(big) and len(set(small)) == len(small) and
               neural.dtype == classical.dtype == np.float32 and
               neural.shape == (len(ids), len(big)) and classical.shape == (len(ids), len(small)),
               'Invalid test matrix shapes, feature names or dtype')
    for start in range(0, len(ids), 4096):
        block = neural[start:start + 4096]
        s3.require(np.isfinite(block).all() and np.array_equal(block[:, columns], classical[start:start + 4096]),
                   'Test representations disagree on encoded features in shared claim order')


def load_comparators(run, bench):
    s3.require(bench['named_baseline_candidate_id'] == 'B1-ols' and
               (bench['overall_family'], bench['overall_candidate_id']) == ('B3', 'B3-04') and
               bench['models']['B3']['parameters']['alpha'] == 1.0, 'Unexpected benchmark selection')
    validation = pd.read_csv(run / 'results/family_comparison.csv', float_precision='round_trip').set_index('family')
    models = {}
    for name, family, estimator_type in [('OLS', 'B1', LinearRegression), ('Gamma', 'B3', GammaRegressor)]:
        entry = bench['models'][family]
        path = run / entry['path']
        s3.verify_digest(path, entry['sha256'])
        wrapper = joblib.load(path)
        s3.require(isinstance(wrapper.estimator, estimator_type) and
                   wrapper.candidate_id == bench['family_winners'][family] and
                   wrapper.feature_names == bench['ordered_classical_features'] and
                   wrapper.schema_sha256 == bench['schema_hashes']['classical_output_schema.csv'],
                   f'{name} frozen estimator, candidate or schema mismatch')
        if name == 'Gamma':
            s3.require(wrapper.estimator.alpha == 1.0, 'Gamma wrapper alpha mismatch')
        models[name] = (wrapper, {'family': family, 'candidate_id': wrapper.candidate_id,
                                  'training_seconds': entry['fit_seconds'], 'complexity': s3.complexity(wrapper.estimator),
                                  'parameter_count': int(np.size(wrapper.estimator.coef_)) + 1,
                                  'validation_rmse': validation.at[family, 'validation_rmse'],
                                  'validation_mae': validation.at[family, 'validation_mae'],
                                  'validation_metric_source': 'Section 3 family comparison'})
    return models


def score_jointly(stage, root, models, ids, neural_raw, neural, thresholds, inference_seconds):
    # Section 3 checks the outcome array against the released metadata and the exact IDs.
    part = read_partition(root, 'test')
    meta = part['meta']
    s3.require(np.array_equal(part['id'], ids) and np.array_equal(meta.id, ids) and
               meta.id.is_unique and meta['split'].eq('test').all(), 'Test claims do not align with forecasts')
    paired = meta[METADATA].reset_index(drop=True).copy()
    paired['observed'] = part['y']
    summary, tails = [], []
    for name in ('OLS', 'Gamma', 'MLP'):
        if name == 'MLP':
            raw = neural_raw
            elapsed = inference_seconds
            v = neural['validation_metrics']
            info = {'family': 'MLP', 'candidate_id': 'frozen_MLP', 'training_seconds': neural['training_seconds'],
                    'parameter_count': neural['parameter_count'], 'complexity': f"{neural['parameter_count']} neural parameters",
                    'validation_rmse': v['rmse'], 'validation_mae': v['mae'], 'validation_metric_source': 'neural freeze'}
        else:
            wrapper, info = models[name]
            started = perf_counter()
            raw = wrapper.predict_raw(part['X'])
            elapsed = perf_counter() - started
        metrics, tail = s3.measure_test(part['y'], raw, thresholds['p90'], thresholds['p99'])
        s3.require(metrics['n'] == len(ids), f'{name} evaluation count mismatch')
        paired[f'{name}_raw'] = raw
        paired[name] = project(raw)
        summary.append({'model': name, **info, 'status': 'evaluated', **metrics, 'prediction_seconds': elapsed})
        tails.extend({'model': name, 'family': info['family'], 'candidate_id': info['candidate_id'], **row} for row in tail)
    base_rmse = {row['model']: row['rmse'] for row in summary}
    for row in summary:
        for label, comparator in [('ols', 'OLS'), ('strongest_conventional', 'Gamma')]:
            base = base_rmse[comparator]
            difference = base - row['rmse']
            row[f'rmse_improvement_vs_{label}'] = difference
            row[f'rmse_improvement_pct_vs_{label}'] = 100.0 * difference / base if base else None
    paired_file = stage / 'paired_test.parquet'
    paired.to_parquet(paired_file, index=False)
    paired_digest = sha(paired_file)
    write_csv(tails, stage / 'final_tails.csv')
    receipt = {'status': 'complete', 'partition': 'test', 'records': len(ids), 'unit': '2025 USD',
               'model_order': ['OLS', 'Gamma', 'MLP'], 'columns': paired.columns.tolist(),
               'observed_column': 'observed', 'projected_prediction_columns': ['OLS', 'Gamma', 'MLP'],
               'bias_definition': 'prediction minus observation', 'paired_test_sha256': paired_digest,
               'tail_thresholds': thresholds, 'final_tails_sha256': sha(stage / 'final_tails.csv')}
    receipt_path = stage / 'paired_receipt.json'
    write_json(receipt_path, receipt)
    receipt_digest = sha(receipt_path)
    for row in summary:
        row['paired_receipt_sha256'] = receipt_digest
        row['paired_test_sha256'] = paired_digest
    write_csv(summary, stage / 'final_scores.csv')


def verify_output(out):
    """Verify the official receipt and its transitive binding of the per-claim results."""
    official = s3.read_json(out / 'comparison_receipt.json')
    s3.require(official['status'] == 'complete' and official['test_evaluated'] is True, 'Incomplete comparison')
    for name in ('final_scores.csv', 'final_tails.csv'):
        s3.verify_digest(out / name, official['output_sha256'][name])
    scores = pd.read_csv(out / 'final_scores.csv')
    s3.require(scores.model.tolist() == ['OLS', 'Gamma', 'MLP'], 'Final model set or order mismatch')
    receipt_path = out / 'paired_receipt.json'
    paired_path = out / 'paired_test.parquet'
    receipt = s3.read_json(receipt_path)
    s3.require(scores.paired_receipt_sha256.eq(sha(receipt_path)).all() and
               scores.paired_test_sha256.eq(receipt['paired_test_sha256']).all() and
               scores.n.eq(receipt['records']).all() and
               official['output_sha256']['final_tails.csv'] == receipt['final_tails_sha256'],
               'Paired receipt differs from official comparison')
    s3.verify_digest(paired_path, receipt['paired_test_sha256'])
    return official


def run_final(root, benchmark, run):
    out = run / 'final'
    s3.require(not run.is_relative_to(root) and not run.is_relative_to(benchmark),
               'Use a Section 4 run outside the release and frozen benchmark')
    freeze = run / 'neural_freeze.json'
    bench_freeze = benchmark / 'benchmark_freeze.json'
    neural = s3.read_json(freeze)
    bench = s3.read_json(bench_freeze)
    s3.validate_neural(neural, bench, sha(bench_freeze), freeze)
    scoring_digests = {name: sha(PROJECT / name) for name in SCORING_FILES}
    s3.require(all(neural['scoring_code_sha256'].get(name) == digest for name, digest in scoring_digests.items()),
               'Current scoring code differs from the neural freeze')
    v = neural['validation_metrics']
    s3.require(all(k in v for k in ('rmse', 'mae')), 'Neural freeze lacks validation metrics')
    replay_path = run / 'validation_replay.json'
    replay_digest = sha(replay_path)
    replay = s3.read_json(replay_path)
    s3.require(replay_digest == neural['development_file_sha256']['validation_replay.json'] and
               replay == neural['validation_replay'] and replay['status'] == 'PASS' and
               replay['model_sha256'] == neural['model_sha256'] and
               replay['n'] == s3.SPLITS['validation'][0], 'Validation replay did not verify the frozen checkpoint')
    timing_path = run / 'test_inference.json'
    timing_digest = sha(timing_path)
    timing = s3.read_json(timing_path)
    seconds = timing['inference_seconds']
    s3.require(type(seconds) in (float, int) and math.isfinite(seconds) and seconds >= 0, 'Invalid test inference timing')
    ids = np.load(root / 'data/processed/id_test.npy', allow_pickle=False)
    compat, full_digest = prepare_forecasts(run, ids)
    s3.require(timing['model_sha256'] == neural['model_sha256'] and timing['predictions_sha256'] == full_digest and
               timing['n'] == len(ids) and timing['torch_threads'] == 1, 'Inference receipt does not bind the forecast to the frozen model, IDs or timing policy')
    args = SimpleNamespace(run=benchmark, release_root=root, neural_freeze=freeze, neural_predictions=compat,
                           neural_predict_seconds=seconds, output_dir=out)
    bench, neural, ids, raw, thresholds, binding = s3.input_contract(args)
    s3.require(neural['unit'] == bench['target']['unit'] == '2025 USD' and
               neural['tail_thresholds'] == thresholds and neural['schema_hashes'] == bench['schema_hashes'] and
               neural['ordered_neural_features'] == bench['ordered_neural_features'] and
               neural['ordered_classical_features'] == bench['ordered_classical_features'] and
               neural['ordered_id_references']['test'] == {'path': 'data/processed/id_test.npy', 'sha256': binding['test_ids_sha256']} and
               neural['benchmark_model_sha256'] == {f: bench['models'][f]['sha256'] for f in ('B1', 'B3')},
               'Frozen target unit, diagnostic cutoffs, test IDs, benchmark estimators, or feature schema differ')
    s3.verify_digest(timing_path, timing_digest)
    s3.verify_digest(replay_path, replay_digest)
    s3.verify_digest(run / 'predictions/test.parquet', full_digest)
    check_feature_rows(root, ids, bench)
    models = load_comparators(benchmark, bench)
    binding.update(section4_prediction_sha256=full_digest, test_inference_report_sha256=timing_digest,
                   validation_replay_sha256=replay_digest, scoring_code_sha256=scoring_digests, test_rows=len(ids),
                   cpu_threads_per_model=1,
                   benchmark_estimator_sha256={name: bench['models'][info['family']]['sha256'] for name, (_, info) in models.items()})
    state_path = benchmark / 'final_test_state.json'
    if state_path.exists() and s3.read_json(state_path).get('status') == 'complete':
        s3.require(s3.read_json(state_path)['binding'] == binding, 'This benchmark was committed to different final inputs')
        s3.require(verify_output(out)['binding'] == binding, 'Existing final receipt has a different input binding')
        return out
    # Section 3 takes the exclusive lock and commits the binding before invoking this callback.
    with threadpool_limits(limits=1):
        s3.publish_once(benchmark, out, binding,
                        lambda stage: score_jointly(stage, root, models, ids, raw, neural, thresholds, seconds))
    s3.require(verify_output(out)['binding'] == binding, 'Published receipt differs from its input binding')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('release-root', 'benchmark-run', 'run'):
        parser.add_argument('--' + name, type=lambda value: Path(value).expanduser().resolve(), required=True)
    args = parser.parse_args()
    print(f'Frozen joint comparison: {run_final(args.release_root, args.benchmark_run, args.run)}')


if __name__ == '__main__':
    main()
