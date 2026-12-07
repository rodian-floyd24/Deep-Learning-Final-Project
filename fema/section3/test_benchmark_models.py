"""Independent arithmetic and estimator-policy checks on small deterministic fixtures."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import warnings

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning

from section3 import benchmark_models as bm


class BenchmarkModelChecks(unittest.TestCase):
    def setUp(self):
        # Include an asymmetric positive response, an independent validation-only sentinel,
        # and one feature with nonzero mean so mistaken intercept penalties are visible.
        self.train = {"X": np.array([[1.], [2.], [3.], [4.]]), "y": np.array([100., 110., 150., 280.]),
                      "id": np.array([91, 23, 42, 14], dtype=np.int64)}
        self.spec = {"feature_names": ["age"], "classical_schema_sha256": "test", "gamma_retry": {"max_iter": 5000}}

    def fit(self, family, params, ridge_lambda=None):
        row = {"attempts": [], "fit_seconds": 0.0,
               "fit_ids_int64_bytes_sha256": hashlib.sha256(self.train["id"].tobytes()).hexdigest()}
        candidate = {"family": family, "candidate_id": "fixture", "parameters": params, "ridge_lambda": ridge_lambda}
        model = bm.fit_candidate(candidate, self.train, self.spec, row)
        return model, row

    def test_shared_projection_and_metrics_against_manual_scores(self):
        observed = np.array([2.0, 6.0, 4.0])
        raw = np.array([-1.0, 2.0, 9.0])
        forecast = bm.project(raw)
        np.testing.assert_array_equal(forecast, [0, 2, 9])
        result = bm.scores(observed, forecast)
        self.assertAlmostEqual(result["rmse"], 15.0 ** .5)
        self.assertAlmostEqual(result["mae"], 11.0 / 3)
        self.assertAlmostEqual(result["r2"], 1.0 - 45.0 / 8)
        self.assertAlmostEqual(result["bias"], -1.0 / 3)
        self.assertAlmostEqual(result["aggregate_ratio"], 11 / 12)
        self.assertTrue(np.all(np.abs(forecast - observed) <= np.abs(raw - observed)))

    def test_nonfinite_and_undefined_are_explicit(self):
        for value in [np.nan, np.inf, -np.inf]:
            with self.assertRaises(ValueError):
                bm.project([1.0, value])
        result = bm.scores([3., 3.], [2., 6.])
        self.assertIsNone(result["r2"])
        self.assertIn("constant", result["undefined_reason"])
        self.assertAlmostEqual(result["aggregate_ratio"], 8 / 6)
        self.assertIsNone(bm.scores([0.], [2.])["aggregate_ratio"])

    def test_dummy_uses_training_mean_on_any_rows(self):
        model, row = self.fit("B0", {"strategy": "mean"})
        np.testing.assert_array_equal(model.predict([[-999.], [0.], [999.]]), [160., 160., 160.])
        self.assertEqual(row["attempts"][0]["fit_rows"], 4)

    def test_ridge_sample_penalty_and_unpenalized_intercept(self):
        x, y = self.train["X"][:, 0], self.train["y"]
        lam = 0.7
        params = {"alpha": 4 * lam, "fit_intercept": True, "solver": "svd"}
        wrapper, _ = self.fit("B2", params, lam)
        centered = x - x.mean()
        slope = sum(centered * (y - y.mean())) / (sum(centered ** 2) + 4 * lam)
        self.assertAlmostEqual(wrapper.estimator.coef_[0], slope)
        self.assertAlmostEqual(wrapper.estimator.intercept_, y.mean() - slope * x.mean())
        with self.assertRaises(ValueError):
            self.fit("B2", {**params, "alpha": lam}, lam)

    def test_gamma_inversion_and_portable_prediction(self):
        params = {"alpha": 0.1, "fit_intercept": True, "solver": "newton-cholesky",
                  "tol": 1e-8, "max_iter": 2000}
        wrapper, _ = self.fit("B3", params)
        points = np.array([[1.5], [3.5]])
        dollar_mean = 160. * np.exp(wrapper.estimator.intercept_ + points[:, 0] * wrapper.estimator.coef_[0])
        self.assertEqual(wrapper.target_scale, 160.)
        np.testing.assert_allclose(wrapper.predict(points), dollar_mean, rtol=1e-12, atol=1e-10)
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "gamma.joblib"
            joblib.dump(wrapper, model_path)
            loaded = joblib.load(model_path)
            np.testing.assert_array_equal(loaded.predict_raw(points), wrapper.predict_raw(points))
            self.assertEqual(loaded.feature_names, ["age"])

    def test_gamma_retries_convergence_only_at_the_declared_settings(self):
        class ConvergenceFixture:
            def __init__(self, **parameters):
                self.parameters = parameters

            def fit(self, X, y):
                if self.parameters["max_iter"] == 2000:
                    warnings.warn("fixture: maximum iterations", ConvergenceWarning)
                self.n_iter_ = 3
                return self

        params = {"alpha": 0.01, "tol": 1e-8, "max_iter": 2000}
        with patch.dict(bm.FAMILIES, {"B3": ("Gamma fixture", ConvergenceFixture)}):
            _, row = self.fit("B3", params)
        self.assertEqual([a["max_iter"] for a in row["attempts"]], [2000, 5000])
        self.assertEqual([a["parameters"]["alpha"] for a in row["attempts"]], [0.01, 0.01])
        self.assertEqual([a["parameters"]["tol"] for a in row["attempts"]], [1e-8, 1e-8])
        self.assertEqual(row["attempts"][0]["warnings"][0]["category"], "ConvergenceWarning")

    def test_selection_uses_full_precision_and_eligible_status(self):
        def row(family, candidate, score, status="eligible"):
            return dict(family=family, candidate_id=candidate, model_label=family, validation_rmse=score,
                        status=status, failure_reason="synthetic failure" if status == "ineligible" else "")
        rows = [row("B0", "B0", 5), row("B1", "B1", 4), row("B2", "B2-01", 3.1111113),
                row("B2", "B2-03", 3.1111112), row("B2", "B2-02", 3.1111112),
                row("B3", "B3-01", 1, "ineligible"), row("B4", "B4", 6)]
        winners = {r["family"]: r for r in bm.comparison(rows)}
        self.assertEqual(winners["B2"]["candidate_id"], "B2-02")
        self.assertTrue(winners["B2"]["selected_overall"])
        self.assertEqual(winners["B3"]["status"], "unavailable")
        self.assertEqual(winners["B4"]["rmse_improvement_pct_vs_dummy"], -20.0)


if __name__ == "__main__":
    unittest.main()
