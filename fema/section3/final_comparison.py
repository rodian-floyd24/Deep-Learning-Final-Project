"""Score the frozen OLS, conventional winner and external MLP predictions once in Section 4."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from section3.benchmark_models import project, scores, write_csv
from section3.data_access import read_partition
from section3.release_contract import ARCHIVE_SHA, SPLITS, sha, write_json


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_digest(path, expected):
    require(sha(path) == expected, f"Digest mismatch in {path}")


def timestamp(value):
    time = datetime.fromisoformat(value)
    require(time.tzinfo is not None and time <= datetime.now(timezone.utc), "Invalid freeze timestamp")
    return time


def validate_predictions(frame, ordered_ids):
    require(frame.columns.tolist() == ["id", "raw_prediction"], "Expected exactly id and raw_prediction")
    require(frame.id.dtype == np.int64 and frame.id.is_unique and np.array_equal(frame.id, ordered_ids),
            "Neural forecast IDs must match the frozen test IDs in exact order")
    require(pd.api.types.is_numeric_dtype(frame.raw_prediction) and not pd.api.types.is_bool_dtype(frame.raw_prediction),
            "Raw predictions must be numeric dollar values")
    raw = frame.raw_prediction.to_numpy(dtype=np.float64)
    require(np.isfinite(raw).all(), "Neural forecasts contain nonfinite values")
    return raw


def validate_neural(manifest, benchmark, freeze_sha, manifest_path):
    required = {"release_sha256", "benchmark_freeze_sha256", "model_path", "model_sha256", "architecture",
                "hyperparameters", "seed_policy", "stopping_procedure", "selection_decision", "fit_partition",
                "selection_partition", "test_evaluated", "frozen_utc", "neural_columns", "training_seconds",
                "parameter_count"}
    require(required <= manifest.keys(), f"Neural freeze missing fields: {sorted(required - manifest.keys())}")
    require(manifest["release_sha256"] == benchmark["release_sha256"] == ARCHIVE_SHA, "Wrong neural release")
    require(manifest["benchmark_freeze_sha256"] == freeze_sha, "Neural freeze names a different benchmark")
    require(manifest["fit_partition"] == "train" and manifest["selection_partition"] == "validation"
            and manifest["test_evaluated"] is False and manifest["neural_columns"] == 115,
            "Neural fit/selection scope, test status or input width differs from the handoff")
    require(timestamp(manifest["frozen_utc"]) >= timestamp(benchmark["frozen_utc"]),
            "Neural freeze predates the benchmark freeze it references")
    for key in ("architecture", "seed_policy", "stopping_procedure", "selection_decision"):
        require(bool(manifest[key]) and (not isinstance(manifest[key], str) or manifest[key].strip()),
                f"Missing frozen neural {key}")
    require(isinstance(manifest["hyperparameters"], dict), "Expected frozen hyperparameter dictionary")
    validation = manifest.get("validation_metrics", {})
    require(isinstance(validation, dict), "Optional validation_metrics must be a dictionary")
    for metric in ("rmse", "mae"):
        if metric in validation:
            v = validation[metric]
            require(type(v) in (int, float) and math.isfinite(v) and v >= 0,
                    f"Invalid frozen neural validation {metric}")
    cost = manifest["training_seconds"]
    require(type(cost) in (int, float) and math.isfinite(cost) and cost >= 0, "Invalid neural training time")
    require(type(manifest["parameter_count"]) is int and manifest["parameter_count"] > 0,
            "Expected a positive integer for the neural parameter count")
    model_path = Path(manifest["model_path"])
    require(not model_path.is_absolute(), "The neural model path must be relative to its manifest")
    verify_digest(manifest_path.parent / model_path, manifest["model_sha256"])


def input_contract(args):
    run, root = args.run, args.release_root
    freeze_path = run / "benchmark_freeze.json"
    bench = read_json(freeze_path)
    require(bench["release_sha256"] == ARCHIVE_SHA and bench["test_evaluated"] is False
            and bench["refit_on_validation"] is False and bench["model_fit_partition"] == "train"
            and bench["selection_partition"] == "validation", "Section 3 freeze has incompatible scope")
    require(bench["schema_widths"] == {"classical": 108, "neural": 115}, "Invalid frozen schema widths")
    config_path = run / "benchmark_config.json"
    verify_digest(config_path, bench["config_sha256"])
    spec = read_json(config_path)
    complete = read_json(run / "verification/delivery_checks.json")
    require(complete["status"] == "PASS" and complete["test_evaluated"] is False, "Incomplete Section 3 run")
    inventory = read_json(run / "verification/run_files_sha256.json")
    for name in ["benchmark_freeze.json", "results/family_comparison.csv", "results/tail_thresholds.json",
                 "verification/release_receipt.json"]:
        verify_digest(run / name, inventory[name])
    receipt_path = run / "verification/release_receipt.json"
    verify_digest(receipt_path, spec["receipt_sha256"])
    receipt = read_json(receipt_path)
    require(receipt["archive_sha256"] == ARCHIVE_SHA == spec["release_sha256"], "Release identity mismatch")
    checksum_file = root / "SHA256SUMS"
    verify_digest(checksum_file, receipt["payload_manifest_sha256"])
    hashes = {name: digest for digest, name in (line.split("  ", 1) for line in checksum_file.read_text().splitlines())}
    artifacts = ["data/processed/X_classical_test.npy", "data/processed/X_test.npy", "data/processed/id_test.npy",
                 "data/processed/y_test.npy", "data/processed/cohort.parquet", "data/processed/split_assignments.parquet",
                 "artifacts/preprocessing_manifest.json", "tables/output_schema.csv", "tables/classical_output_schema.csv",
                 "data/processed/y_train.npy"]
    for rel in artifacts:
        verify_digest(root / rel, hashes[rel])
    preprocessing = read_json(root / "artifacts/preprocessing_manifest.json")
    require(preprocessing["target_unit"] == bench["target"]["unit"] == "2025 USD", "Target unit mismatch")
    for filename, mode in [("output_schema.csv", "neural"), ("classical_output_schema.csv", "classical")]:
        names = pd.read_csv(root / "tables" / filename).feature.tolist()
        require(names == bench[f"ordered_{mode}_features"] and len(names) == bench["schema_widths"][mode]
                and hashes[f"tables/{filename}"] == bench["schema_hashes"][filename], "Schema order/hash mismatch")
    for family, entry in bench["models"].items():
        verify_digest(run / entry["path"], entry["sha256"])
        require(family in bench["family_winners"], "Saved model has no frozen winning candidate")
    require(("B1" in bench["models"] or "B1" in bench.get("unavailable_families", {}))
            and ("B1" not in bench["models"] or bench["family_winners"]["B1"] == bench["named_baseline_candidate_id"])
            and bench["family_winners"][bench["overall_family"]] == bench["overall_candidate_id"],
            "Inconsistent benchmark candidate identities")
    freeze_hash = sha(freeze_path)
    neural_hash = sha(args.neural_freeze)
    neural = read_json(args.neural_freeze)
    verify_digest(args.neural_freeze, neural_hash)
    validate_neural(neural, bench, freeze_hash, args.neural_freeze)
    neural_pred_hash = sha(args.neural_predictions)
    if "predictions_sha256" in neural:
        require(neural["predictions_sha256"] == neural_pred_hash, "Neural forecast-file digest mismatch")
    ids = np.load(root / "data/processed/id_test.npy", allow_pickle=False)
    require(ids.shape == (SPLITS["test"][0],), "Unexpected released test ID count")
    raw = validate_predictions(pd.read_parquet(args.neural_predictions), ids)
    verify_digest(args.neural_predictions, neural_pred_hash)
    thresholds = read_json(run / "results/tail_thresholds.json")
    train_y = np.load(root / "data/processed/y_train.npy", allow_pickle=False)
    expected = np.quantile(train_y, [.90, .99], method="linear")
    require(np.array_equal(expected, [thresholds["p90"], thresholds["p99"]]), "Frozen training tail cutoffs disagree")
    binding = {"release_sha256": ARCHIVE_SHA, "benchmark_freeze_sha256": freeze_hash,
               "neural_freeze_sha256": neural_hash, "neural_weights_sha256": neural["model_sha256"],
               "neural_prediction_sha256": neural_pred_hash, "neural_predict_seconds": args.neural_predict_seconds,
               "output_dir": str(args.output_dir), "test_ids_sha256": hashes["data/processed/id_test.npy"],
               "test_targets_sha256": hashes["data/processed/y_test.npy"],
               "neural_schema_sha256": hashes["tables/output_schema.csv"],
               "classical_schema_sha256": hashes["tables/classical_output_schema.csv"]}
    return bench, neural, ids, raw, thresholds, binding


def complexity(estimator):
    if hasattr(estimator, "coef_"):
        return f"{np.size(estimator.coef_)} coefficients and one intercept"
    if hasattr(estimator, "n_iter_") and hasattr(estimator, "max_leaf_nodes"):
        return f"{estimator.n_iter_} boosting iterations, at most {estimator.max_leaf_nodes} leaves per tree"
    return "One fitted training mean"


def measure_test(y, raw, p90, p99):
    """Pure scoring routine; also exercised on synthetic arrays during Section 3."""
    raw = np.asarray(raw, dtype=np.float64)
    pred = project(raw)
    all_scores = scores(y, pred)
    all_scores.update(negative_count=int((raw < 0).sum()), negative_fraction=float((raw < 0).mean()),
                      raw_minimum=float(raw.min()))
    err_sq = np.square(y - pred)
    total = err_sq.sum()
    tails = []
    bands = [("inclusive", "at_or_above_p90", y >= p90), ("inclusive", "at_or_above_p99", y >= p99),
             ("exclusive", "below_p90", y < p90), ("exclusive", "p90_to_below_p99", (y >= p90) & (y < p99)),
             ("exclusive", "at_or_above_p99", y >= p99)]
    for scope, band, mask in bands:
        tails.append({"scope": scope, "band": band, "train_p90": p90, "train_p99": p99,
                      **scores(y[mask], pred[mask]), "sse_share": float(err_sq[mask].sum() / total) if total else None,
                      "sse_share_undefined_reason": "" if total else "zero overall squared error"})
    return all_scores, tails


def evaluate(args, bench, neural, ids, neural_raw, thresholds, stage):
    # This is the only read of test responses for predictive performance.
    part = read_partition(args.release_root, "test")
    require(np.array_equal(part["id"], ids), "Test cohort changed after forecast alignment")
    summary, tails = [], []
    validation = pd.read_csv(args.run / "results/family_comparison.csv").set_index("family")
    families = list(dict.fromkeys(["B1", bench["overall_family"]]))
    for family in [*families, "MLP"]:
        if family == "B1" and family not in bench["models"]:
            summary.append({"family": family, "candidate_id": bench.get("named_baseline_candidate_id"),
                            "status": "unavailable", "failure_reason": str(bench["unavailable_families"][family])})
            continue
        if family == "MLP":
            raw = neural_raw
            cost, predict_cost = neural["training_seconds"], args.neural_predict_seconds
            cid, description = "frozen_MLP", f'{neural["parameter_count"]} neural parameters'
            v = neural.get("validation_metrics", {})
            val_rmse, val_mae = v.get("rmse"), v.get("mae")
        else:
            entry = bench["models"][family]
            model = joblib.load(args.run / entry["path"])
            cid = bench["family_winners"][family]
            require(model.candidate_id == cid and model.feature_names == bench["ordered_classical_features"]
                    and model.schema_sha256 == bench["schema_hashes"]["classical_output_schema.csv"],
                    "Loaded estimator differs from the accepted input schema or candidate")
            begin = perf_counter()
            raw = model.predict_raw(part["X"])
            predict_cost = perf_counter() - begin
            cost = entry["fit_seconds"]
            description = complexity(model.estimator)
            val_rmse, val_mae = validation.loc[family, ["validation_rmse", "validation_mae"]]
        m, t = measure_test(part["y"], raw, thresholds["p90"], thresholds["p99"])
        summary.append({"family": family, "candidate_id": cid, **m, "status": "evaluated", "training_seconds": cost,
                        "prediction_seconds": predict_cost, "complexity": description,
                        "validation_rmse": val_rmse, "validation_mae": val_mae,
                        "validation_metric_source": ("Section 3 family comparison" if family != "MLP" else
                                                     "neural freeze; empty metrics were not supplied")})
        tails.extend({"family": family, "candidate_id": cid, **row} for row in t)
    benchmarks = {row["family"]: row["rmse"] for row in summary if row["status"] == "evaluated"}
    for row in summary:
        for prefix, family in [("ols", "B1"), ("strongest_conventional", bench["overall_family"])]:
            base = benchmarks.get(family)
            diff = base - row["rmse"] if base is not None and row["status"] == "evaluated" else None
            row[f"rmse_improvement_vs_{prefix}"] = diff
            row[f"rmse_improvement_pct_vs_{prefix}"] = 100 * diff / base if diff is not None and base else None
    write_csv(summary, stage / "final_scores.csv")
    write_csv(tails, stage / "final_tails.csv")


def atomic_json(path, document):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmpname = Path(tmp.name)
    try:
        write_json(tmpname, document)
        os.replace(tmpname, path)
    finally:
        tmpname.unlink(missing_ok=True)


def publish_once(run, out, binding, score):
    """Bind inputs before outcome access; an interrupted process can retry only those same inputs."""
    lock_path = run / "final_test.lock"
    state_path = run / "final_test_state.json"
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("A final comparison already has the run lock") from exc
        prior = read_json(state_path) if state_path.exists() else None
        if prior:
            require(prior["binding"] == binding, "This benchmark was committed to different final inputs")
            if prior["status"] == "complete":
                raise FileExistsError("Final comparison already completed")
        if out.exists():
            # Recover if directory publication succeeded immediately before the process died.
            if prior and (out / "comparison_receipt.json").is_file():
                receipt = read_json(out / "comparison_receipt.json")
                require(receipt["binding"] == binding, "Existing comparison receipt differs")
                for name in ("final_scores.csv", "final_tails.csv"):
                    verify_digest(out / name, receipt["output_sha256"][name])
                atomic_json(state_path, {"status": "complete", "binding": binding})
                return
            raise FileExistsError(f"Use a new output directory: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(state_path, {"status": "running", "binding": binding})
        try:
            with tempfile.TemporaryDirectory(dir=out.parent, prefix=".final-test-") as tmp:
                stage = Path(tmp) / "comparison"
                stage.mkdir()
                score(stage)
                receipt = {
                    "status": "complete", "test_evaluated": True,
                    "completed_utc": datetime.now(timezone.utc).isoformat(), "binding": binding,
                    "projection": "maximum(0, finite raw 2025-dollar prediction)",
                    "neural_prediction_source": "Externally supplied forecasts bound to the frozen weight and forecast digests",
                    "output_sha256": {name: sha(stage / name) for name in ("final_scores.csv", "final_tails.csv")},
                }
                write_json(stage / "comparison_receipt.json", receipt)
                if out.exists():
                    raise FileExistsError(f"Output appeared during final scoring: {out}")
                stage.rename(out)
            atomic_json(state_path, {"status": "complete", "binding": binding})
        except Exception as exc:
            atomic_json(state_path, {"status": "failed", "binding": binding, "error": str(exc)})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "release-root", "neural-freeze", "neural-predictions", "output-dir"):
        parser.add_argument("--" + name, type=lambda s: Path(s).expanduser().resolve(), required=True)
    parser.add_argument("--neural-predict-seconds", type=float, required=True)
    args = parser.parse_args()
    require(math.isfinite(args.neural_predict_seconds) and args.neural_predict_seconds >= 0,
            "Neural prediction time must be finite and nonnegative")
    require(not args.output_dir.is_relative_to(args.release_root), "Output cannot be in the immutable release")
    bench, neural, ids, raw, thresholds, binding = input_contract(args)
    with threadpool_limits(limits=4):
        publish_once(args.run, args.output_dir, binding,
                     lambda stage: evaluate(args, bench, neural, ids, raw, thresholds, stage))
    print(f"Frozen comparison is available at {args.output_dir}")


if __name__ == "__main__":
    main()
