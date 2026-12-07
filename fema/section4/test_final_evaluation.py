"""Exercise the production scorer end to end on a four-claim artificial release."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor, LinearRegression
from threadpoolctl import threadpool_limits

from section3.benchmark_models import FrozenRegressor
from section3.release_contract import ARCHIVE_SHA, sha, write_json
from section4 import final_evaluation as final


def synthetic_run(folder):
    release, bench, run = [folder / name for name in ['release', 'bench', 'neural']]
    data = release / 'data/processed'
    for d in [data, release / 'tables', release / 'artifacts', bench / 'results', bench / 'verification',
              bench / 'models', run / 'predictions']:
        d.mkdir(parents=True)
    ids = np.array([104, 17, 62, 3], dtype=np.int64)
    y = np.array([2., 4., 8., 12.])
    dates = pd.to_datetime(['2021-06-01', '2021-04-01', '2022-09-01', '2023-08-01'])
    meta = pd.DataFrame({'id': ids, 'split': 'test', 'dateOfLoss': dates, 'loss_year': dates.year,
                         'countyCode': '001', 'occupancy_group': ['a', 'a', 'b', 'b'], 'target_2025': y})
    meta.to_parquet(data / 'cohort.parquet', index=False)
    meta[['id', 'split', 'dateOfLoss']].to_parquet(data / 'split_assignments.parquet', index=False)
    X = np.zeros((4, 115), np.float32)
    X[:, 0] = np.array([0., 1., 2., 3.])
    X[:, -1] = np.array([1., 0., 1., 0.])
    for name, array in [('id_test', ids), ('y_test', y), ('y_train', y), ('X_test', X), ('X_classical_test', X[:, :108])]:
        np.save(data / (name + '.npy'), array)
    names = [f'column{i}' for i in range(115)]
    schema = {}
    for name, features in [('output_schema.csv', names), ('classical_output_schema.csv', names[:108])]:
        path = release / 'tables' / name
        pd.DataFrame({'feature': features}).to_csv(path, index=False)
        schema[name] = sha(path)
    write_json(release / 'artifacts/preprocessing_manifest.json', {'target_unit': '2025 USD'})
    (release / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(release)}\n'
                                                for p in release.rglob('*') if p.is_file()))
    receipt = bench / 'verification/release_receipt.json'
    write_json(receipt, {'archive_sha256': ARCHIVE_SHA, 'payload_manifest_sha256': sha(release / 'SHA256SUMS')})
    config = bench / 'benchmark_config.json'
    write_json(config, {'release_sha256': ARCHIVE_SHA, 'receipt_sha256': sha(receipt)})
    models, winners = {}, {'B1': 'B1-ols', 'B3': 'B3-04'}
    for family, estimator in [('B1', LinearRegression()), ('B3', GammaRegressor(alpha=1.0))]:
        with threadpool_limits(limits=1):
            estimator.fit(X[:, :108].astype(float), np.array([2., 3., 7., 10.]))
        wrapper = FrozenRegressor(estimator, 1., names[:108], winners[family], schema['classical_output_schema.csv'])
        path = bench / f'models/{family}.joblib'
        joblib.dump(wrapper, path)
        models[family] = dict(path=str(path.relative_to(bench)), sha256=sha(path), fit_seconds=.5,
                              parameters={'alpha': 1.} if family == 'B3' else {})
    table = bench / 'results/family_comparison.csv'
    pd.DataFrame({'family': ['B1', 'B3'], 'validation_rmse': [2., 3.], 'validation_mae': [1., 2.]}).to_csv(table, index=False)
    cuts = bench / 'results/tail_thresholds.json'
    write_json(cuts, dict(zip(('p90', 'p99'), np.quantile(y, [.9, .99], method='linear'))))
    now = datetime.now(timezone.utc)
    bench_freeze = bench / 'benchmark_freeze.json'
    write_json(bench_freeze, {'release_sha256': ARCHIVE_SHA, 'test_evaluated': False, 'refit_on_validation': False,
                              'model_fit_partition': 'train', 'selection_partition': 'validation', 'config_sha256': sha(config),
                              'schema_widths': {'neural': 115, 'classical': 108}, 'target': {'unit': '2025 USD'},
                              'ordered_neural_features': names, 'ordered_classical_features': names[:108], 'schema_hashes': schema,
                              'models': models, 'family_winners': winners, 'named_baseline_candidate_id': 'B1-ols',
                              'overall_family': 'B3', 'overall_candidate_id': 'B3-04', 'frozen_utc': (now - timedelta(days=1)).isoformat()})
    write_json(bench / 'verification/run_files_sha256.json', {str(p.relative_to(bench)): sha(p) for p in [receipt, table, cuts, bench_freeze]})
    write_json(bench / 'verification/delivery_checks.json', {'status': 'PASS', 'test_evaluated': False})
    weights = run / 'weights.bin'
    weights.write_bytes(b'synthetic checkpoint')
    replay = {'status': 'PASS', 'model_sha256': sha(weights), 'n': 3}
    write_json(run / 'validation_replay.json', replay)
    write_json(run / 'neural_freeze.json', {'release_sha256': ARCHIVE_SHA, 'benchmark_freeze_sha256': sha(bench_freeze),
                                            'model_path': 'weights.bin', 'model_sha256': sha(weights), 'architecture': 'synthetic',
                                            'hyperparameters': {}, 'seed_policy': 'seed 42', 'stopping_procedure': 'fixed',
                                            'selection_decision': 'validation', 'fit_partition': 'train', 'selection_partition': 'validation',
                                            'test_evaluated': False, 'frozen_utc': now.isoformat(), 'neural_columns': 115,
                                            'training_seconds': 1., 'parameter_count': 18, 'validation_metrics': {'rmse': 2., 'mae': 1.},
                                            'unit': '2025 USD', 'tail_thresholds': final.s3.read_json(cuts),
                                            'schema_hashes': schema, 'ordered_neural_features': names, 'ordered_classical_features': names[:108],
                                            'benchmark_model_sha256': {k: v['sha256'] for k, v in models.items()},
                                            'ordered_id_references': {'test': {'path': 'data/processed/id_test.npy', 'sha256': sha(data / 'id_test.npy')}},
                                            'development_file_sha256': {'validation_replay.json': sha(run / 'validation_replay.json')},
                                            'validation_replay': replay, 'scoring_code_sha256': {n: sha(final.PROJECT / n) for n in final.SCORING_FILES}})
    forecasts = run / 'predictions/test.parquet'
    pd.DataFrame({'id': ids, 'raw_prediction': [-1., 5., 8., 14.], 'prediction': [0., 5., 8., 14.]}).to_parquet(forecasts, index=False)
    write_json(run / 'test_inference.json', {'inference_seconds': .01, 'n': len(ids), 'model_sha256': sha(weights),
                                            'predictions_sha256': sha(forecasts), 'torch_threads': 1})
    return release, bench, run, ids


class Section4FinalChecks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.release, self.bench, self.run, self.ids = synthetic_run(Path(temp.name))
        lengths = patch.dict(final.s3.SPLITS, {'test': (4, 2021, 2023), 'validation': (3, 2019, 2020)})
        lengths.start()
        self.addCleanup(lengths.stop)

    def execute(self):
        return final.run_final(self.release, self.bench, self.run)

    def test_one_outcome_read_for_three_models_and_repeat_publication(self):
        with patch.object(final, 'read_partition', wraps=final.read_partition) as read:
            out = self.execute()
            self.assertEqual(self.execute(), out)
            read.assert_called_once_with(self.release, 'test')
        paired = pd.read_parquet(out / 'paired_test.parquet')
        self.assertEqual(paired.columns.tolist(), final.METADATA + ['observed', 'OLS_raw', 'OLS', 'Gamma_raw', 'Gamma', 'MLP_raw', 'MLP'])
        np.testing.assert_array_equal(paired.id, self.ids)
        np.testing.assert_array_equal(paired.MLP, [0., 5., 8., 14.])
        scores = pd.read_csv(out / 'final_scores.csv', float_precision='round_trip').set_index('model')
        self.assertEqual(scores.loc['MLP', 'rmse'], 1.5)
        self.assertEqual(scores.loc['MLP', 'mae'], 1.25)
        self.assertEqual(scores.loc['MLP', 'bias'], .25)
        self.assertEqual(scores.loc['MLP', 'aggregate_ratio'], 27/26)
        self.assertEqual(scores.loc['MLP', 'negative_count'], 1)
        for name, key in [('Gamma', 'strongest_conventional'), ('OLS', 'ols')]:
            difference = scores.loc[name, 'rmse'] - 1.5
            self.assertAlmostEqual(scores.loc['MLP', f'rmse_improvement_vs_{key}'], difference)
            self.assertAlmostEqual(scores.loc['MLP', f'rmse_improvement_pct_vs_{key}'], 100*difference/scores.loc[name, 'rmse'])
            self.assertEqual(scores.loc[name, 'parameter_count'], 109)
        self.assertLess(scores.loc['MLP', 'rmse_improvement_vs_ols'], 0.)
        self.assertTrue(scores.n.eq(4).all())
        self.assertTrue(final.verify_output(out)['test_evaluated'])
        state = final.s3.read_json(self.bench / 'final_test_state.json')
        self.assertEqual(state, {'status': 'complete', 'binding': final.verify_output(out)['binding']})
        self.assertEqual(state['binding']['section4_prediction_sha256'], sha(self.run / 'predictions/test.parquet'))
        self.assertEqual(state['binding']['neural_prediction_sha256'], sha(self.run / 'predictions/test_section3_input.parquet'))

    def test_paired_tampering_rejected_without_rescoring(self):
        out = self.execute()
        with (out / 'paired_test.parquet').open('ab') as stream:
            stream.write(b'changed')
        with patch.object(final, 'read_partition') as read, self.assertRaisesRegex(ValueError, 'Digest mismatch'):
            self.execute()
        read.assert_not_called()

    def test_forecast_pairing_and_shared_projection_fail_closed(self):
        path = self.run / 'predictions/test.parquet'
        good = pd.read_parquet(path)
        for bad in [good.iloc[::-1].copy(), good.assign(id=[104, 104, 62, 3]), good.assign(raw_prediction=[-1., np.nan, 8., 14.]),
                    good.assign(prediction=[-1., 5., 8., 14.])]:
            bad.to_parquet(path, index=False)
            with patch.object(final, 'read_partition') as read, self.assertRaises(ValueError):
                self.execute()
            read.assert_not_called()
        self.assertFalse((self.bench / 'final_test_state.json').exists())

    def test_changed_feature_rows_and_forged_inference_receipt(self):
        path = self.release / 'data/processed/X_classical_test.npy'
        X = np.load(path)
        np.save(path, X[::-1])
        with self.assertRaisesRegex(ValueError, 'representations disagree'):
            final.check_feature_rows(self.release, self.ids, final.s3.read_json(self.bench / 'benchmark_freeze.json'))
        np.save(path, X)
        receipt = self.run / 'test_inference.json'
        info = final.s3.read_json(receipt)
        write_json(receipt, {**info, 'model_sha256': 'wrong-checkpoint'})
        with patch.object(final, 'read_partition') as read, self.assertRaisesRegex(ValueError, 'Inference receipt'):
            self.execute()
        read.assert_not_called()


if __name__ == '__main__':
    unittest.main()
