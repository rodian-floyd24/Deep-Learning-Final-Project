"""Frozen conventional payment-severity experiments. All model predictions use 2025 USD."""
from dataclasses import dataclass
import hashlib
from itertools import product
import json
from pathlib import Path
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from packaging.version import Version
from scipy.linalg import LinAlgWarning
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import GammaRegressor, LinearRegression, Ridge
from threadpoolctl import threadpool_limits


FAMILIES = {
    "B0": ("Training mean", DummyRegressor),
    "B1": ("OLS with nonnegative projection", LinearRegression),
    "B2": ("Ridge", Ridge),
    "B3": ("Gamma GLM (log link)", GammaRegressor),
    "B4": ("Histogram gradient boosting", HistGradientBoostingRegressor),
}
PARTITIONS = ("train", "validation")


def make_spec(release_root):
    """Resolve all estimator settings and schema definitions before evaluating outcomes."""
    root = Path(release_root)
    schema = root / "tables/classical_output_schema.csv"
    manifest_file = root / "artifacts/preprocessing_manifest.json"
    manifest = json.loads(manifest_file.read_text())
    n_train = int(manifest["fit_records"])
    candidates = []

    def add(family, candidate_id, estimator, ridge_lambda=None):
        candidates.append({
            "family": family,
            "candidate_id": candidate_id,
            "estimator": type(estimator).__name__,
            "parameters": estimator.get_params(deep=False),
            "ridge_lambda": ridge_lambda,
        })

    add("B0", "B0-mean", DummyRegressor(strategy="mean"))
    add("B1", "B1-ols", LinearRegression(fit_intercept=True, positive=False))
    for index, penalty in enumerate([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0], 1):
        add("B2", f"B2-{index:02d}", Ridge(alpha=n_train * penalty, solver="svd",
                                           fit_intercept=True), penalty)
    gamma_solver = "newton-cholesky" if Version(sklearn.__version__) >= Version("1.2") else "lbfgs"
    for index, alpha in enumerate([0.0, 0.01, 0.1, 1.0], 1):
        add("B3", f"B3-{index:02d}", GammaRegressor(alpha=alpha, fit_intercept=True, solver=gamma_solver,
                                                    max_iter=2000, tol=1e-8))
    for index, (rate, leaves, iterations) in enumerate(product([0.05, 0.1], [15, 31], [100, 300]), 1):
        estimator = HistGradientBoostingRegressor(
            loss="squared_error", min_samples_leaf=100, l2_regularization=0.0, early_stopping=False,
            categorical_features=None, random_state=42, learning_rate=rate,
            max_leaf_nodes=leaves, max_iter=iterations,
        )
        add("B4", f"B4-{index:02d}", estimator)
    with schema.open("rb") as stream:
        schema_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    with manifest_file.open("rb") as stream:
        manifest_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    columns = pd.read_csv(schema, keep_default_na=False)
    if columns["feature"].tolist() != manifest["classical_feature_names"]:
        raise ValueError("Classical schema disagrees with the fitted manifest")
    return {
        "seed": 42, "thread_limit": 4, "computation_dtype": "float64",
        "split_contract": {
            "train": {"years": [2000, 2018], "rows": 98832},
            "validation": {"years": [2019, 2020], "rows": 7805},
            "test": {"years": [2021, 2023], "rows": 46414, "evaluation": "deferred"},
        },
        "target": {"field": "target_2025", "unit": manifest["target_unit"],
                   "population": "Observed finite positive building payments in the defined Florida cohort"},
        "feature_names": manifest["classical_feature_names"],
        "feature_sources": columns["source_field"].tolist(),
        "reference_categories": manifest["reference_categories"],
        "classical_schema_sha256": schema_sha256,
        "preprocessing_manifest_sha256": manifest_sha256,
        "neural_width": len(manifest["feature_names"]),
        "estimator_library": f"scikit-learn {sklearn.__version__}",
        "candidates": candidates,
        "ridge_objective": "mean squared error + lambda * sum(coef**2); sklearn alpha = n_train * lambda; unpenalized intercept",
        "gamma_solver_reason": ("newton-cholesky supported by installed sklearn" if gamma_solver == "newton-cholesky"
                                else "newton-cholesky unavailable before sklearn 1.2; use lbfgs for every Gamma candidate"),
        "gamma_target_scale": "mean of training targets; fit y / mean, then return mean * estimator.predict(X)",
        "gamma_retry": {"condition": "first fit raises only convergence warning, no numerical failure",
                        "max_iter": 5000, "all_other_parameters": "unchanged"},
        "projection": "First reject nonfinite raw predictions; then apply maximum(0, predicted dollars) to every model",
        "metrics": ["rmse", "mae", "r2", "bias", "aggregate_ratio"],
        "bias_convention": "prediction minus observed; unweighted records",
        "selection": "Minimum eligible validation dollar RMSE, then candidate_id ascending; no refit",
        "diagnostic_policy": {"residual": "observed minus projected prediction",
                              "training_prediction_quantile_bins": 10, "tail_threshold_quantiles": [0.90, 0.99],
                              "sparse_n_less_than": 30, "quantile_method": "linear"},
    }


def project(raw):
    """The only postprocessing used for primary scores. Reject NaN and either infinity."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 1 or not np.isfinite(raw).all():
        raise ValueError("Expected a one-dimensional vector of finite raw dollar predictions")
    return np.maximum(0.0, raw)


def scores(y, pred):
    """Unweighted dollar scores for aligned rows. A positive bias indicates overprediction."""
    y, pred = np.asarray(y, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    if y.ndim != 1 or pred.shape != y.shape or not (np.isfinite(y).all() and np.isfinite(pred).all()):
        raise ValueError("Scoring requires aligned one-dimensional finite observed/predicted values")
    if not len(y):
        return dict(n=0, rmse=None, mae=None, bias=None, r2=None, aggregate_ratio=None,
                    observed_total=0.0, predicted_total=0.0, undefined_reason="empty group")
    with np.errstate(over="raise", invalid="raise"):
        err = pred - y
        squared_error = np.square(err).sum()
        centered_sum = np.square(y - y.mean()).sum()
        constant = np.all(y == y[0])
        total, predicted_total = float(y.sum()), float(pred.sum())
        reasons = []
        if constant:
            reasons.append("R2 undefined: constant observed response")
        if total == 0:
            reasons.append("aggregate ratio undefined: zero observed total")
        return dict(n=len(y), rmse=float(np.sqrt(squared_error / len(y))),
                    mae=float(np.abs(err).mean()), bias=float(err.mean()),
                    r2=None if constant else float(1.0 - squared_error / centered_sum),
                    aggregate_ratio=None if total == 0 else float(predicted_total / total),
                    observed_total=total, predicted_total=predicted_total, undefined_reason="; ".join(reasons))


@dataclass
class FrozenRegressor:
    """Training-fitted estimator, scale, domain rule and input schema used at inference."""
    estimator: object
    target_scale: float
    feature_names: list
    candidate_id: str
    schema_sha256: str

    def predict_raw(self, X):
        if isinstance(X, pd.DataFrame) and X.columns.tolist() != self.feature_names:
            raise ValueError("DataFrame columns do not match frozen feature order")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError("Matrix width does not match frozen feature order")
        with np.errstate(over="raise", invalid="raise"):
            raw = np.asarray(self.estimator.predict(X), dtype=np.float64) * self.target_scale
        if raw.shape != (X.shape[0],) or not np.isfinite(raw).all():
            raise ValueError("Nonfinite or malformed raw predictions")
        if isinstance(self.estimator, GammaRegressor) and not np.all(raw > 0):
            raise ValueError("Numerical failure: nonpositive Gamma mean")
        return raw

    def predict(self, X):
        return project(self.predict_raw(X))


def fit_candidate(candidate, train, spec, row):
    family = candidate["family"]
    params = candidate["parameters"].copy()
    X, y = train["X"], train["y"]
    scale = float(y.mean()) if family == "B3" else 1.0
    if family == "B2" and params["alpha"] != len(y) * candidate["ridge_lambda"]:
        raise ValueError("Ridge alpha differs from n_train multiplied by lambda")
    scaled_y = y / scale if family == "B3" else y
    row["target_scale"] = scale
    while True:
        estimator = FAMILIES[family][1](**params)
        attempt = {"number": len(row["attempts"]) + 1, "max_iter": params.get("max_iter"),
                   "parameters": params.copy(), "fit_partition": "train", "fit_rows": len(X),
                   "fit_ids_int64_bytes_sha256": row["fit_ids_int64_bytes_sha256"]}
        row["attempts"].append(attempt)
        started = perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                estimator.fit(X, scaled_y)
            except Exception as exc:
                attempt["status"] = "failed"
                attempt["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                attempt["seconds"] = perf_counter() - started
                row["fit_seconds"] += attempt["seconds"]
                attempt["iterations"] = getattr(estimator, "n_iter_", None)
                if attempt["iterations"] is not None:
                    attempt["iterations"] = np.asarray(attempt["iterations"]).tolist()
                attempt["warnings"] = [{"category": w.category.__name__, "message": str(w.message)} for w in captured]

        numerical = [w for w in captured if issubclass(w.category, (LinAlgWarning, RuntimeWarning))]
        if numerical:
            attempt["status"] = "numerical warning"
            raise ArithmeticError("; ".join(str(w.message) for w in numerical))
        convergence = [w for w in captured if issubclass(w.category, ConvergenceWarning)]
        if convergence:
            attempt["status"] = "convergence warning"
            if family == "B3" and attempt["number"] == 1:
                params["max_iter"] = spec["gamma_retry"]["max_iter"]
                continue
            raise ArithmeticError("; ".join(str(w.message) for w in convergence))
        attempt["status"] = "completed"
        row["convergence_status"] = "converged" if family == "B3" else "completed"
        return FrozenRegressor(estimator, scale, list(spec["feature_names"]), candidate["candidate_id"],
                               spec["classical_schema_sha256"])


def evaluate_candidate(wrapper, dev, row):
    predictions = {}
    for split in PARTITIONS:
        part = dev[split]
        started = perf_counter()
        raw = wrapper.predict_raw(part["X"])
        predicted = project(raw)
        row[f"{split}_predict_seconds"] = perf_counter() - started
        if row["family"] == "B0" and not np.all(raw == dev["train"]["y"].mean()):
            raise ValueError("Dummy prediction differs from the exact training mean")
        for prefix, values in [(split, predicted), (split + "_raw", raw)]:
            for key, value in scores(part["y"], values).items():
                row[f"{prefix}_{key}"] = value
        row[f"{split}_negative_count"] = int(np.count_nonzero(raw < 0))
        row[f"{split}_negative_fraction"] = float(np.mean(raw < 0))
        row[f"{split}_raw_minimum"] = float(raw.min())
        predictions[split] = (raw, predicted)
    return predictions


def comparison(rows):
    """Sort on binary float values prior to CSV rendering, retaining unavailable families."""
    winners = []
    for family, (label, _) in FAMILIES.items():
        candidates = [row for row in rows if row["family"] == family]
        eligible = [row for row in candidates if row["status"] == "eligible"]
        if eligible:
            best = min(eligible, key=lambda row: (row["validation_rmse"], row["candidate_id"]))
            winners.append({**best, "model_path": f"models/{family}.joblib"})
        else:
            winners.append({"family": family, "model_label": label, "candidate_id": None, "status": "unavailable",
                            "model_path": None, "failure_reason": " | ".join(
                                f'{row["candidate_id"]}: {row["failure_reason"]}' for row in candidates)})
    eligible = sorted((row for row in winners if row["status"] == "eligible"),
                      key=lambda row: (row["validation_rmse"], row["candidate_id"]))
    ranks = {row["family"]: i for i, row in enumerate(eligible, 1)}
    scores_by_family = {row["family"]: row["validation_rmse"] for row in eligible}
    for row in winners:
        row["rank"] = ranks.get(row["family"])
        row["selected_overall"] = row["rank"] == 1
        for name, family in [("dummy", "B0"), ("ols", "B1")]:
            base = scores_by_family.get(family)
            difference = base - row["validation_rmse"] if base is not None and row["rank"] else None
            row[f"rmse_improvement_vs_{name}"] = difference
            row[f"rmse_improvement_pct_vs_{name}"] = (100 * difference / base
                                                      if difference is not None and base else None)
    return winners


def write_csv(rows, path):
    """Keep nested fitting logs and estimator settings machine-readable inside CSV cells."""
    flat = [{k: json.dumps(v, sort_keys=True, ensure_ascii=False) if isinstance(v, (dict, list)) else v
             for k, v in row.items()} for row in rows]
    pd.DataFrame(flat).to_csv(path, index=False, float_format="%.17g")


def run_models(dev, spec, out):
    """Fit only the training partition, select on validation, and save fitted family winners."""
    if set(dev) != set(PARTITIONS):
        raise ValueError("Development data must contain exactly train and validation partitions")
    out = Path(out)
    if (out / "results/candidate_results.json").exists() or (out / "benchmark_freeze.json").exists():
        raise FileExistsError("Model results already exist at this output location")
    for subdir in ("results", "models", "predictions"):
        (out / subdir).mkdir(parents=True, exist_ok=True)
    for split in PARTITIONS:
        part = dev[split]
        if (part["X"].dtype != np.float64 or part["y"].dtype != np.float64
                or part["X"].shape != (len(part["id"]), len(spec["feature_names"]))
                or part["y"].shape != (len(part["id"]),)):
            raise ValueError(f"{split}: invalid development matrix/target schema")
    train = dev["train"]
    fit_ids = hashlib.sha256(np.ascontiguousarray(train["id"]).tobytes()).hexdigest()
    retained = {}
    rows = []
    with threadpool_limits(limits=spec["thread_limit"]):
        for candidate in spec["candidates"]:
            family, cid = candidate["family"], candidate["candidate_id"]
            row = dict(**candidate, model_label=FAMILIES[family][0], status="attempted", failure_reason=None,
                       convergence_status="not completed", fit_partition="train", fit_rows=len(train["id"]),
                       fit_ids_int64_bytes_sha256=fit_ids, fit_seconds=0.0, attempts=[],
                       ridge_alpha=candidate["parameters"].get("alpha") if family == "B2" else None)
            try:
                model = fit_candidate(candidate, train, spec, row)
                predictions = evaluate_candidate(model, dev, row)
            except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError, MemoryError) as exc:
                row.update(status="ineligible", failure_reason=f"{type(exc).__name__}: {exc}")
            else:
                row["status"] = "eligible"
                key = (row["validation_rmse"], cid)
                if family not in retained or key < retained[family][0]:
                    retained[family] = (key, model, predictions)
            rows.append(row)
            print(f'{cid}: {row["status"]} ({row["fit_seconds"]:.2f}s fitting)', flush=True)
    (out / "results/candidate_results.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    winners = comparison(rows)
    write_csv(rows, out / "results/candidate_results.csv")
    write_csv(winners, out / "results/family_comparison.csv")
    frames = {split: [] for split in PARTITIONS}
    for family, (_, model, predictions) in retained.items():
        joblib.dump(model, out / f"models/{family}.joblib", compress=3)
        if family == "B1":
            coefficients = [
                {"feature_name": "(intercept)", "coefficient": model.estimator.intercept_,
                 "source_field": "", "reference_category": ""}
            ]
            for name, coef, source in zip(model.feature_names, model.estimator.coef_, spec["feature_sources"], strict=True):
                coefficients.append({"feature_name": name, "coefficient": coef, "source_field": source,
                                     "reference_category": spec["reference_categories"].get(source, "")})
            write_csv(coefficients, out / "models/ols_coefficients.csv")
        for split, (raw, pred) in predictions.items():
            frames[split].append(pd.DataFrame({
                "id": dev[split]["id"], "split": split, "family": family, "candidate_id": model.candidate_id,
                "observed": dev[split]["y"], "raw_prediction": raw, "prediction": pred,
            }))
    for split in PARTITIONS:
        if frames[split]:
            pd.concat(frames[split], ignore_index=True).to_parquet(out / f"predictions/{split}.parquet", index=False)
    return winners
