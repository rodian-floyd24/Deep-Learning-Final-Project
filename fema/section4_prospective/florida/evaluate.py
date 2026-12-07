"""Replay the frozen Florida holdout and evaluate its models on 2024 loss claims."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))

from section3.benchmark_models import project, scores, write_csv
from section3.release_contract import sha, write_json
from section4.final_evaluation import load_comparators
from section4.neural import cpu_setup, load_checkpoint, prediction

NEURAL = PROJECT / "section4/runs/neural_01"
BENCHMARK = PROJECT / "section3/runs/benchmark_01"
RELEASE = PROJECT / "section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts"
RAIN = PROJECT / "section4_rainfall/claims"
PREPARED = RAIN / "prepared"
LABELS = RAIN / "withheld/y_fresh.npy"
MODELS = ("OLS", "Gamma", "MLP")


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_hash(path, expected):
    require(sha(path) == expected, f"SHA-256 mismatch for {path}")


def bind_inputs():
    """Validate matrices and construct eligibility flags without opening label values."""
    source = read_json(PREPARED / "fresh_manifest.json")
    require(source["loss_year"] == 2024 and source["source_snapshot"] == "2026-11-16T00:00:00.000Z",
            "Unexpected 2024 source snapshot")
    require(source["event_coverage"]["eventDesignationNumber"]["overlap_records"] == 0,
            "A 2024 event overlaps a previously used event identifier")
    manifest = RAIN / "source/manifest.json"
    verify_hash(manifest, source["source_manifest_sha256"])
    verify_hash(RELEASE / "artifacts/neural_preprocessor.joblib", source["original_preprocessor_sha256"])
    for filename, digest in source["input_sha256"].items():
        verify_hash(PREPARED / filename, digest)
    path = PREPARED / "metadata_fresh.parquet"
    verify_hash(path, source["metadata"]["file_sha256"])

    metadata = pd.read_parquet(path)
    ids = np.load(PREPARED / "id_fresh.npy", allow_pickle=False)
    require(metadata.id.is_unique and metadata.loss_year.eq(2024).all(), "Unexpected 2024 cohort IDs or year")
    np.testing.assert_array_equal(metadata.id, ids)
    require(metadata.asOfDate.eq(pd.Timestamp("2026-11-16")).all(), "Mixed source dates")
    eligible = metadata.openDate.ge(metadata.dateOfLoss) & metadata.openDate.le(metadata.asOfDate)
    np.testing.assert_array_equal(metadata.intake_valid, eligible)
    metadata["mature"] = eligible & ((metadata.openDate + pd.DateOffset(months=24)) <= metadata.asOfDate)
    event_codes = read_json(HERE / "protocol.json")["prespecified_events"]
    designation = metadata.eventDesignationNumber.astype("string").str.strip()
    require(designation[designation.notna()].isin([*event_codes, "", "0"]).all(),
            "Unexpected designated 2024 event, revise source labeling before evaluating")
    metadata["storm"] = designation.map(event_codes).fillna("Undesignated")
    require(set(metadata.storm) == {*event_codes.values(), "Undesignated"}, "Missing prespecified 2024 cohort")

    neural = np.load(PREPARED / "X_fresh.npy", allow_pickle=False)
    classical = np.load(PREPARED / "X_classical_fresh.npy", allow_pickle=False)
    require(tuple(neural.shape) == (len(ids), 115) and tuple(classical.shape) == (len(ids), 108)
            and neural.dtype == classical.dtype == np.float32
            and np.isfinite(neural).all() and np.isfinite(classical).all(), "Unexpected fresh feature matrices")
    return source, metadata, neural, classical


def forecast(classical, neural, model, scale, comparators):
    with threadpool_limits(limits=1):
        estimates = {name: wrapper.predict_raw(classical)
                     for name, (wrapper, _) in comparators.items()}
    estimates["MLP"] = prediction(model, torch.from_numpy(neural), scale)
    return estimates


def add_scores(rows, group, period, cohort, storm="All", weight="claim"):
    require(len(group) > 0, f"Empty {period} / {cohort} / {storm} cohort")
    observed = group.observed.to_numpy(dtype=np.float64)
    for name in MODELS:
        estimates = group[name].to_numpy(dtype=np.float64)
        result = scores(observed, estimates)
        if weight != "claim":
            grouping = {"equal loss year": "loss_year", "equal storm": "storm"}[weight]
            model_err = group.assign(squared_error=np.square(observed-estimates),
                                     absolute_error=np.abs(observed-estimates))
            group_errors = model_err.groupby(grouping, observed=True)[["squared_error", "absolute_error"]].mean()
            result["rmse"] = float(np.sqrt(group_errors.squared_error.mean()))
            result["mae"] = float(group_errors.absolute_error.mean())
        rows.append({"period": period, "cohort": cohort, "event": storm, "weight": weight,
                     "model": name, "n": result["n"], "rmse": result["rmse"], "mae": result["mae"],
                     "observed_total": result["observed_total"], "predicted_total": result["predicted_total"],
                     "shortfall": result["observed_total"] - result["predicted_total"],
                     "aggregate_ratio": result["aggregate_ratio"]})


def main():
    protocol_hash = "8d2793fdc549abe70b796d22d2d9a2fda21f5a0fa8b5bb22f7aa889be17dba59"
    verify_hash(HERE / "protocol.json", protocol_hash)
    source, metadata, neural, classical = bind_inputs()
    cpu_setup()
    controls = read_json(NEURAL / "neural_freeze.json")
    weights = NEURAL / controls["model_path"]
    verify_hash(weights, controls["model_sha256"])
    benchmark_path = BENCHMARK / "benchmark_freeze.json"
    verify_hash(benchmark_path, controls["benchmark_freeze_sha256"])
    benchmark = read_json(benchmark_path)
    comparators = load_comparators(BENCHMARK, benchmark)
    model, checkpoint = load_checkpoint(weights)
    require(checkpoint["epoch"] == 1 and checkpoint["seed"] == 42 and
            checkpoint["scale"] == controls["target_scale"], "MLP checkpoint details changed")
    shared = [controls["ordered_neural_features"].index(feature)
              for feature in benchmark["ordered_classical_features"]]
    require(controls["ordered_classical_features"] == benchmark["ordered_classical_features"],
            "Neural and conventional freeze schema mismatch")
    np.testing.assert_array_equal(neural[:, shared], classical)
    raw = forecast(classical, neural, model, checkpoint["scale"], comparators)
    for name in MODELS:
        metadata[name] = project(raw[name])
    forecasts = metadata[["id", "intake_valid", "mature", "storm", *MODELS]]
    forecast_path = HERE / "forecasts_2024.parquet"
    forecasts.to_parquet(forecast_path, index=False)
    forecast_hash = sha(forecast_path)

    previous_source = NEURAL / "final/paired_test.parquet"
    previous_receipt = read_json(NEURAL / "final/paired_receipt.json")
    verify_hash(previous_source, previous_receipt["paired_test_sha256"])
    previous = pd.read_parquet(previous_source)
    require(len(previous) == 46_414 and previous.id.is_unique and previous.split.eq("test").all() and
            set(previous.loss_year) == {2021, 2022, 2023}, "Unexpected original Section 4 test population")
    require(not metadata.id.isin(previous.id).any(), "A 2024 claim ID appeared in the original test")
    current_cohort = pd.read_parquet(RELEASE / "data/processed/cohort.parquet", columns=["id", "loss_year"])
    require(not metadata.id.isin(current_cohort.id).any() and current_cohort.loss_year.max() == 2023,
            "2024 IDs overlap the original release")
    orig = RELEASE / "data/processed"
    original_ids = np.load(orig / "id_test.npy", allow_pickle=False)
    np.testing.assert_array_equal(previous.id, original_ids)
    replay = forecast(np.load(orig / "X_classical_test.npy", allow_pickle=False),
                      np.load(orig / "X_test.npy", allow_pickle=False), model, checkpoint["scale"], comparators)
    max_replay_diff = {}
    for name in MODELS:
        original = previous[f"{name}_raw"].to_numpy()
        np.testing.assert_allclose(replay[name], original, rtol=1e-7, atol=1e-5, err_msg=name)
        max_replay_diff[name] = float(np.max(np.abs(replay[name]-original)))

    counts = (metadata.groupby("storm", sort=True).agg(n_positive=("id", "size"),
                                                       n_intake_valid=("intake_valid", "sum"),
                                                       n_mature=("mature", "sum"))
              .reset_index())
    counts["mature_share_of_positive"] = counts.n_mature / counts.n_positive
    counts.to_csv(HERE / "maturity_2024.csv", index=False)

    verify_hash(LABELS, source["target"]["sha256"])
    observed = np.load(LABELS, allow_pickle=False)
    require(observed.shape == (len(metadata),) and np.isfinite(observed).all() and (observed > 0).all(),
            "Unexpected 2024 outcome values")
    metadata["observed"] = observed
    require(sha(forecast_path) == forecast_hash, "Pre-score predictions changed")

    rows = []
    for year, group in previous.groupby("loss_year"):
        add_scores(rows, group, str(year), "Original test replay")
    for weight in ("claim", "equal loss year"):
        add_scores(rows, previous, "2021–2023", "Original test replay", weight=weight)
    add_scores(rows, previous[previous.loss_year.ne(2022)], "2021 + 2023", "2022 exclusion sensitivity")
    for cohort, eligible in (("At least 24 months from opening", metadata.mature),
                             ("Any valid claim opening", metadata.intake_valid)):
        period = metadata.loc[eligible]
        add_scores(rows, period, "2024", cohort)
        for event, group in period.groupby("storm"):
            add_scores(rows, group, "2024", cohort, storm=event)
    named_mature = metadata[metadata.mature & metadata.storm.ne("Undesignated")]
    for weight in ("claim", "equal storm"):
        add_scores(rows, named_mature, "2024", "At least 24 months from opening",
                   storm="Helene + Milton", weight=weight)
    write_csv(rows, HERE / "scores.csv")
    write_json(HERE / "receipt.json", {
        "protocol_sha256": protocol_hash, "protocol": "protocol.json",
        "original_test_forecasts_sha256": previous_receipt["paired_test_sha256"],
        "benchmark_freeze_sha256": sha(benchmark_path), "neural_freeze_sha256": sha(NEURAL / "neural_freeze.json"),
        "mlp_weights_sha256": sha(weights), "original_test_forecast_max_abs_diff_2025_usd": max_replay_diff,
        "source_manifest_sha256": source["source_manifest_sha256"], "fresh_manifest_sha256": sha(PREPARED / "fresh_manifest.json"),
        "2024_fresh_source": source["source_snapshot"], "target_sha256": source["target"]["sha256"],
        "forecasts_2024_sha256": forecast_hash, "scores_sha256": sha(HERE / "scores.csv"),
        "maturity_counts_sha256": sha(HERE / "maturity_2024.csv"),
        "positive_2024": len(metadata), "valid_opening_2024": int(metadata.intake_valid.sum()),
        "mature_2024": int(metadata.mature.sum()), "original_test_n": len(previous),
        "original_test_2022_share": float(previous.loss_year.eq(2022).mean()),
        "model_fitting_or_tuning": False, "processed_2025_loss_rows": 0,
    })
    print(counts.to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


if __name__ == "__main__":
    main()
