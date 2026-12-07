"""Future-comparison checks using only short synthetic arrays and temporary directories."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from section3.benchmark_models import FrozenRegressor
from section3 import final_comparison as final
from section3.release_contract import sha


class FinalComparisonChecks(unittest.TestCase):
    def test_external_forecasts_require_exact_ids_order_and_finite_dollars(self):
        ids = np.array([60, 10, 50], dtype=np.int64)
        frame = pd.DataFrame({"id": ids, "raw_prediction": [2., -3., 11.]})
        np.testing.assert_array_equal(final.validate_predictions(frame, ids), [2., -3., 11.])
        for bad in [frame.iloc[::-1], frame.assign(id=[60, 60, 50]), frame.assign(raw_prediction=[1., np.inf, 3.]),
                    frame.assign(extra=0)]:
            with self.assertRaises(ValueError):
                final.validate_predictions(bad, ids)

    def test_neural_freeze_rejects_weight_tampering_test_selection_and_wrong_benchmark(self):
        now = datetime.now(timezone.utc)
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            weights = folder / "weights.bin"
            weights.write_bytes(b"fixed synthetic model")
            bench = {"release_sha256": final.ARCHIVE_SHA, "frozen_utc": (now - timedelta(days=1)).isoformat()}
            neural = {"release_sha256": final.ARCHIVE_SHA, "benchmark_freeze_sha256": "synthetic-freeze",
                      "model_path": weights.name, "model_sha256": sha(weights), "architecture": {"layers": [1]},
                      "hyperparameters": {}, "seed_policy": "fixed 42", "stopping_procedure": "fixed epochs",
                      "selection_decision": "chosen on validation", "fit_partition": "train",
                      "selection_partition": "validation", "test_evaluated": False, "frozen_utc": now.isoformat(),
                      "neural_columns": 115, "training_seconds": 1., "parameter_count": 3}
            def verify(manifest):
                final.validate_neural(manifest, bench, "synthetic-freeze", folder / "frozen.json")
            verify(neural)
            for key, value in [("benchmark_freeze_sha256", "other"), ("test_evaluated", True),
                               ("selection_partition", "test"), ("neural_columns", 140)]:
                with self.assertRaises(ValueError):
                    verify({**neural, key: value})
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                verify(neural)

    def test_full_preflight_rejects_swapped_synthetic_target_file(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            release, run = root / "release", root / "benchmark"
            for directory in [release / "data/processed", release / "tables", release / "artifacts",
                              run / "verification", run / "results", run / "models"]:
                directory.mkdir(parents=True, exist_ok=True)
            classical, neural = [f"c{i}" for i in range(108)], [f"n{i}" for i in range(115)]
            for filename, names in [("output_schema.csv", neural), ("classical_output_schema.csv", classical)]:
                pd.DataFrame({"feature":names}).to_csv(release / "tables" / filename, index=False)
            final.write_json(release / "artifacts/preprocessing_manifest.json", {"target_unit":"2025 USD"})
            ids, y = np.array([4, 8, 2]), np.array([1., 2., 5.])
            data = release / "data/processed"
            np.save(data / "id_test.npy", ids)
            np.save(data / "y_test.npy", y)
            np.save(data / "y_train.npy", y)
            np.save(data / "X_test.npy", np.zeros((3, 115), dtype=np.float32))
            np.save(data / "X_classical_test.npy", np.zeros((3, 108), dtype=np.float32))
            for filename in ("cohort.parquet", "split_assignments.parquet"):
                pd.DataFrame({"id":ids}).to_parquet(data / filename)
            hashes = {p.relative_to(release).as_posix():sha(p) for p in release.rglob("*") if p.is_file()}
            (release / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k,v in hashes.items()))
            receipt = run / "verification/release_receipt.json"
            final.write_json(receipt, {"archive_sha256":final.ARCHIVE_SHA,
                                       "payload_manifest_sha256":sha(release / "SHA256SUMS")})
            config = run / "benchmark_config.json"
            final.write_json(config, {"receipt_sha256":sha(receipt), "release_sha256":final.ARCHIVE_SHA})
            now = datetime.now(timezone.utc)
            classical_file = run / "models/B1.joblib"
            classical_file.write_bytes(b"synthetic frozen weights for contract verification")
            bench = {"release_sha256":final.ARCHIVE_SHA, "test_evaluated":False, "refit_on_validation":False,
                     "model_fit_partition":"train", "selection_partition":"validation", "config_sha256":sha(config),
                     "schema_widths":{"classical":108,"neural":115}, "target":{"unit":"2025 USD"},
                     "ordered_classical_features":classical, "ordered_neural_features":neural,
                     "schema_hashes":{p.name:sha(p) for p in (release / "tables").iterdir()},
                     "family_winners":{"B1":"B1-ols"}, "named_baseline_candidate_id":"B1-ols",
                     "overall_family":"B1", "overall_candidate_id":"B1-ols",
                     "models":{"B1":{"path":"models/B1.joblib","sha256":sha(classical_file)}},
                     "frozen_utc":(now - timedelta(hours=1)).isoformat()}
            final.write_json(run / "benchmark_freeze.json", bench)
            final.write_json(run / "verification/delivery_checks.json", {"status":"PASS","test_evaluated":False})
            (run / "results/family_comparison.csv").write_text("family\nB1\n")
            p90,p99 = np.quantile(y,[.9,.99])
            final.write_json(run / "results/tail_thresholds.json", {"p90":p90,"p99":p99})
            final.write_json(run / "verification/run_files_sha256.json",
                             {p.relative_to(run).as_posix():sha(p) for p in run.rglob("*") if p.is_file()})
            weights = root / "network.bin"
            weights.write_bytes(b"synthetic")
            neural_freeze = root / "neural.json"
            final.write_json(neural_freeze, {"release_sha256":final.ARCHIVE_SHA,
                             "benchmark_freeze_sha256":sha(run / "benchmark_freeze.json"),
                             "model_path":weights.name, "model_sha256":sha(weights), "architecture":"fixture",
                             "hyperparameters":{}, "seed_policy":"fixed", "stopping_procedure":"fixed epochs",
                             "selection_decision":"validation", "fit_partition":"train",
                             "selection_partition":"validation", "test_evaluated":False, "frozen_utc":now.isoformat(),
                             "neural_columns":115, "training_seconds":1., "parameter_count":3})
            forecasts = root / "predictions.parquet"
            pd.DataFrame({"id":ids,"raw_prediction":y+4}).to_parquet(forecasts)
            args = SimpleNamespace(run=run,release_root=release,neural_freeze=neural_freeze,
                                   neural_predictions=forecasts,neural_predict_seconds=2.,output_dir=root/"out")
            with patch.dict(final.SPLITS, {"test":(3,2021,2023)}):
                _,_,result_ids,raw,_,binding=final.input_contract(args)
                np.testing.assert_array_equal(result_ids,ids)
                np.testing.assert_array_equal(raw,y+4)
                self.assertEqual(binding["neural_prediction_sha256"],sha(forecasts))
                np.save(data / "y_test.npy", y[::-1])
                with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                    final.input_contract(args)

    def test_one_shot_can_resume_identical_failed_comparison_only(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "output"
            binding = {"benchmark": "a", "neural": "b", "predictions": "c", "output": str(out)}
            def success(stage):
                for name in ("final_scores.csv", "final_tails.csv"):
                    (stage / name).write_text("data\n")
            def failure(stage):
                (stage / "partial.csv").write_text("test")
                raise RuntimeError("simulated process failure")
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                final.publish_once(root, out, binding, failure)
            self.assertFalse(out.exists())
            with self.assertRaisesRegex(ValueError, "different final inputs"):
                final.publish_once(root, out, {**binding, "predictions": "other"}, success)
            final.publish_once(root, out, binding, success)
            self.assertTrue((out / "comparison_receipt.json").exists())
            with self.assertRaisesRegex(FileExistsError, "already completed"):
                final.publish_once(root, out, binding, success)

    def test_frozen_thresholds_and_signed_errors(self):
        y = np.array([2., 4., 8., 12.])
        actual, tails = final.measure_test(y, [-1., 5., 8., 14.], 8., 12.)
        self.assertEqual(actual["negative_count"], 1)
        self.assertAlmostEqual(actual["rmse"], 1.5)
        self.assertAlmostEqual(actual["bias"], .25)
        exclusive = [r for r in tails if r["scope"] == "exclusive"]
        self.assertEqual([r["n"] for r in exclusive], [2, 1, 1])
        self.assertAlmostEqual(sum(r["sse_share"] for r in exclusive), 1.)
        self.assertAlmostEqual(exclusive[-1]["sse_share"], 4/9)
        self.assertIsNone(exclusive[-1]["r2"])
        _, perfect = final.measure_test(y, y, 8., 12.)
        self.assertTrue(all(r["sse_share"] is None for r in perfect))

    def test_selected_ols_scored_once_and_unavailable_ols_explicit(self):
        # The real release loader is replaced before evaluating even a single row.
        X = np.array([[0.], [1.], [2.]])
        y = np.array([1., 3., 5.])
        ids = np.array([7, 8, 12])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "results").mkdir()
            stage = root / "staged"
            stage.mkdir()
            vals = pd.DataFrame({"family": ["B1", "B0"], "validation_rmse": [0., 2.],
                                 "validation_mae": [0., 1.]})
            vals.to_csv(root / "results/family_comparison.csv", index=False)
            args = SimpleNamespace(release_root=root / "synthetic-only", run=root, neural_predict_seconds=1.)
            neural = {"training_seconds": 2.0, "parameter_count": 5}
            bench = {"models": {}, "family_winners": {}, "overall_family": "B1",
                     "schema_hashes": {"classical_output_schema.csv": "fixture"}, "ordered_classical_features": ["x"]}
            for family, estimator in [("B0", DummyRegressor()), ("B1", LinearRegression())]:
                model = FrozenRegressor(estimator.fit(X, y), 1., ["x"], family, "fixture")
                joblib.dump(model, root / (family + ".joblib"))
                bench["models"][family] = {"path": family + ".joblib", "fit_seconds": 1.}
                bench["family_winners"][family] = family
            part = {"X": X, "id": ids, "y": y}
            with patch.object(final, "read_partition", return_value=part) as mock_read:
                final.evaluate(args, bench, neural, ids, y + 1, {"p90": 4., "p99": 5.}, stage)
                mock_read.assert_called_once_with(args.release_root, "test")
                result = pd.read_csv(stage / "final_scores.csv")
                self.assertEqual(result.family.tolist(), ["B1", "MLP"])
                self.assertAlmostEqual(result.iloc[1].rmse, 1.)
                self.assertAlmostEqual(result.iloc[1].bias, 1.)
                bench["models"].pop("B1")
                bench.update(overall_family="B0", unavailable_families={"B1": "fixture failed"})
                final.evaluate(args, bench, neural, ids, y + 1, {"p90": 4., "p99": 5.}, stage)
                updated = pd.read_csv(stage / "final_scores.csv")
                self.assertEqual(updated.family.tolist(), ["B1", "B0", "MLP"])
                self.assertEqual(updated.iloc[0].status, "unavailable")
                self.assertTrue(updated.rmse_improvement_vs_ols.isna().all())


if __name__ == "__main__":
    unittest.main()
