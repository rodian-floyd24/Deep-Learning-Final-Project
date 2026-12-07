"""Fit the historical residual correction and issue frozen, feature-only forecasts."""
import argparse
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PROJECT = STUDY.parent
sys.path.insert(0, str(PROJECT))

# Import this before NumPy/Torch so the original one-thread replay environment is preserved.
from section4_large_claims.models import experiment as prior
from section4_rainfall.models import experiment as hybrid
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

require, sha, read_json, save_json = hybrid.require, hybrid.sha, hybrid.read_json, hybrid.save_json
DESIGN = HERE / "design.json"
OLD = PROJECT / "section4_large_claims/models/run_01"
OLD_FREEZE = "db9e6211c713a66389466c4fb52f0b4a7268b99d9ed7452d19c5c781f11f7c70"
SCHEMA = hybrid.RELEASE / "tables/output_schema.csv"
SNAPSHOT = pd.Timestamp("2026-11-16")
CORE = ["log_baseline", "log1p_coverage_nominal", "log_policy_count", "policy_count_unavailable",
        "condo_U", "condo_A", "condo_H", "condo_L", "condo_unknown", "coverage_unavailable",
        "loss_month_sin", "loss_month_cos", "log1p_days_loss_to_open"]


def sources():
    files = [Path(__file__), DESIGN, STUDY / "protocol.json", Path(prior.__file__), SCHEMA]
    return {str(p.relative_to(PROJECT)): sha(p) for p in files}


def load_old():
    require(sha(OLD / "model_freeze.json") == OLD_FREEZE, "Previous tail freeze changed")
    doc = read_json(OLD / "model_freeze.json")
    name = "tail_components.joblib"
    require(sha(OLD / name) == doc["files_sha256"][name], "Previous tail fit changed")
    return joblib.load(OLD / name), doc["selected_weight"]


def feature_matrix(part, baseline):
    # predict_baseline has already applied the original training support to the release matrices.
    names = pd.read_csv(SCHEMA).feature.tolist()
    indices = [i for i, name in enumerate(names) if not name.startswith("coverage_")]
    policy = hybrid.policy_features(part, baseline)
    m = part["meta"]
    loss = pd.to_datetime(m.dateOfLoss)
    delay = (pd.to_datetime(m.openDate) - loss).dt.days.to_numpy()
    require(np.all(delay >= 0), "Negative intake delay")
    angle = 2 * np.pi * (loss.dt.month.to_numpy() - 1) / 12
    x = np.column_stack((policy, ~np.isfinite(policy[:, 1]), np.sin(angle), np.cos(angle),
                         np.log1p(delay), part["X"][:, indices]))
    feature_names = CORE + [names[i] for i in indices]
    require(len(feature_names) == x.shape[1] and not np.isinf(x).any(), "Invalid targeting matrix")
    return x, feature_names


def fit_components(part, baseline, design):
    x, names = feature_matrix(part, baseline)
    y = np.asarray(part["y"], dtype=np.float64)
    scale = design["target_scale"]
    threshold = float(np.quantile(y, 0.95))
    large = y > threshold
    common = design["models"]["common_parameters"]
    residual = HistGradientBoostingRegressor(loss="squared_error", **common)
    risk = HistGradientBoostingClassifier(loss="log_loss", **common)
    residual.fit(x, (y - baseline) / scale)
    risk.fit(x, large)
    gate = float(np.quantile(risk.predict_proba(x)[:, 1], 0.8))
    require(0.0 < gate < 1.0 and residual.n_iter_ == risk.n_iter_ == common["max_iter"],
            "Unexpected fit or gate")
    return {"residual": residual, "risk": risk, "threshold": threshold, "risk_gate": gate,
            "feature_names": names, "target_scale": scale, "train_large": int(large.sum()),
            "clip": design["clip_residual_relative_to_baseline"]}


def components(part, baseline, model, old):
    x, names = feature_matrix(part, baseline)
    require(names == model["feature_names"], "Frozen feature order changed")
    raw = model["residual"].predict(x) * model["target_scale"]
    p = model["risk"].predict_proba(x)[:, 1]
    old_fit, old_weight = old
    old_frame = prior.conditional_forecasts(part, baseline, old_fit)
    frame = pd.DataFrame({"id": part["ids"], "baseline": baseline, "predicted_residual": raw,
                          "tail_probability": p, "high_risk": p >= model["risk_gate"],
                          "old_adjusted": baseline + old_weight * old_frame.increment.to_numpy(),
                          "old_high_risk": old_frame.high_risk.to_numpy()})
    require(np.isfinite(frame[["baseline", "predicted_residual", "tail_probability", "old_adjusted"]]).all().all(),
            "Nonfinite prediction component")
    return frame


def corrected(frame, model, policy, weight):
    base = frame.baseline.to_numpy()
    low, high = model["clip"]
    delta = np.clip(frame.predicted_residual.to_numpy(), low * base, high * base)
    if policy in ("up_high_risk", "up_all"):
        delta = np.maximum(delta, 0.0)
        if policy == "up_high_risk":
            delta = np.where(frame.high_risk, delta, 0.0)
    elif policy != "signed_all":
        raise ValueError("Unknown correction policy")
    result = base + weight * delta
    require(np.isfinite(result).all() and (result > 0).all(), "Invalid positive-payment forecast")
    return result


def select(y, frame, model, design):
    rows = []
    base = prior.scores(y, frame.baseline.to_numpy())
    for policy in design["policies"]:
        for weight in design["weights"]:
            pred = corrected(frame, model, policy, weight)
            score = prior.scores(y, pred)
            rows.append({"policy": policy, "weight": weight, "order": len(rows) + 1,
                         "raised": int(np.sum(pred > frame.baseline)),
                         "lowered": int(np.sum(pred < frame.baseline)),
                         "rmse_pass": score["rmse"] <= base["rmse"],
                         "gap_pass": score["abs_gap"] < base["abs_gap"], **score})
    eligible = [row for row in rows if row["rmse_pass"]]
    if eligible:
        chosen = min(eligible, key=lambda row: (row["abs_gap"], row["rmse"], row["order"]))
    else:
        chosen = min(rows, key=lambda row: (row["rmse"], row["abs_gap"], row["order"]))
    grid = [{"policy": "baseline", "weight": 0.0, "order": 0, "raised": 0, "lowered": 0,
             "rmse_pass": True, "gap_pass": False, **base}, *rows]
    return chosen, grid


def predict(part, baseline, model, old, policy, weight):
    frame = components(part, baseline, model, old)
    frame["adjusted"] = corrected(frame, model, policy, weight)
    frame["increment"] = frame.adjusted - frame.baseline
    return frame[["id", "baseline", "adjusted", "increment", "tail_probability", "predicted_residual",
                  "high_risk", "old_adjusted", "old_high_risk"]]


def fit(stage):
    code = sources()
    design = read_json(DESIGN)
    dev = prior.verify_original()
    train = prior.load_part("train", dev)
    val = prior.load_part("validation", dev)
    require(len(train["ids"]) == 98715 and len(val["ids"]) == 7803, "Historical cohort drift")
    require(np.intersect1d(train["ids"], val["ids"]).size == 0, "Overlapping historical cohorts")
    base = prior.load_baseline()
    old = load_old()
    replay = prior.replay_prior_validation(val, dev, base)
    _, tb = prior.predict_baseline(train, dev, base)
    _, vb = prior.predict_baseline(val, dev, base)
    model = fit_components(train, tb, design)
    frame = components(val, vb, model, old)
    y = np.asarray(val["y"], dtype=np.float64)
    chosen, grid = select(y, frame, model, design)
    frame = predict(val, vb, model, old, chosen["policy"], chosen["weight"])
    old_validation = OLD / "validation_predictions.parquet"
    require(sha(old_validation) == read_json(OLD / "model_freeze.json")["files_sha256"][old_validation.name],
            "Previous historical predictions changed")
    old_frame = pd.read_parquet(old_validation, columns=["id", "baseline", "adjusted", "high_risk"])
    for name, reference in [("id", "id"), ("baseline", "baseline"),
                            ("old_adjusted", "adjusted"), ("old_high_risk", "high_risk")]:
        np.testing.assert_array_equal(frame[name], old_frame[reference])
    joblib.dump(model, stage / "components.joblib", compress=3)
    reload = predict(val, vb, joblib.load(stage / "components.joblib"), old, chosen["policy"], chosen["weight"])
    require(frame.equals(reload), "Saved learner replay disagrees")
    frame["observed"] = y
    frame.to_parquet(stage / "validation_predictions.parquet", index=False)
    require(pd.read_parquet(stage / "validation_predictions.parquet").equals(frame), "Validation write mismatch")
    pd.DataFrame(grid).to_csv(stage / "validation_grid.csv", index=False)
    np.save(stage / "training_ids.npy", train["ids"], allow_pickle=False)
    replay.update({"full_validation_rows": len(frame), "old_baseline_and_tail_rule_replay_exact": True,
                   "new_fitted_model_replay_exact": True})
    save_json(stage / "validation_replay.json", replay)
    require(code == sources(), "Protocol or code changed during training")
    freeze = {"frozen_utc": hybrid.now(), "selected_policy": chosen["policy"], "selected_weight": chosen["weight"],
              "both_validation_aims_met": bool(chosen["rmse_pass"] and chosen["gap_pass"]),
              "fallback": not chosen["rmse_pass"], "threshold_2025usd": model["threshold"],
              "risk_gate_threshold": model["risk_gate"], "train_large": model["train_large"],
              "feature_names": model["feature_names"], "validation_baseline": grid[0], "validation_adjusted": chosen,
              "validation_old_adjusted": prior.scores(y, frame.old_adjusted.to_numpy()),
              "cohorts": {"train": train["cohort"], "validation": val["cohort"]},
              "hist_source_sha256": {"train": train["source_sha256"], "validation": val["source_sha256"]},
              "code_sha256": code, "hybrid_freeze_sha256": prior.OLD_FREEZE, "old_tail_freeze_sha256": OLD_FREEZE,
              "files_sha256": {p.name: sha(p) for p in sorted(stage.iterdir())},
              "numpy": np.__version__, "torch": str(torch.__version__), "sklearn": sklearn.__version__,
              "pandas": pd.__version__, "years_used_for_fit_and_selection": [2000, 2020]}
    save_json(stage / "model_freeze.json", freeze)
    print("Historical freeze", chosen, flush=True)


def frozen(run):
    doc = read_json(run / "model_freeze.json")
    require(doc["code_sha256"] == sources() and doc["hybrid_freeze_sha256"] == prior.OLD_FREEZE
            and doc["old_tail_freeze_sha256"] == OLD_FREEZE, "Frozen model sources changed")
    for name, digest in doc["files_sha256"].items():
        require(sha(run / name) == digest, "Frozen development file changed: " + name)
    return doc


def load_features(folder, year):
    manifest, checks = [read_json(folder / n) for n in ["fresh_manifest.json", "feature_checks.json"]]
    require(manifest["loss_year"] == year and str(manifest["source_snapshot"]).startswith("2026-11-16")
            and checks["status"] == "PASS", "Unexpected fresh cohort or failed feature QA")
    names = ["id_fresh.npy", "metadata_fresh.parquet", "X_fresh.npy", "X_classical_fresh.npy"]
    digests = {name: sha(folder / name) for name in names}
    require(all(manifest["input_sha256"][name] == digest for name, digest in digests.items()),
            "Fresh feature digest mismatch")
    ids = np.load(folder / names[0], allow_pickle=False)
    require(ids.ndim == 1 and pd.Index(ids).is_unique, "Duplicate or nonscalar IDs")
    m = hybrid.ordered(pd.read_parquet(folder / names[1], columns=prior.META), ids, "feature-only target year")
    loss, opened, asof = [pd.to_datetime(m[col]) for col in ("dateOfLoss", "openDate", "asOfDate")]
    require(loss.dt.year.eq(year).all() and m.loss_year.eq(year).all() and asof.eq(SNAPSHOT).all(),
            "Fresh feature dates do not match the declared period and vintage")
    valid = opened.notna() & opened.ge(loss) & opened.le(asof)
    require(m.intake_valid.dtype == bool and np.array_equal(valid, m.intake_valid) and valid.any(),
            "Invalid fresh intake eligibility")
    part = {"ids": ids[valid], "meta": m.loc[valid].reset_index(drop=True), "source_sha256": digests}
    for name, key, width, dtype in [(names[2], "X", 115, np.float32), (names[3], "classical", 108, float)]:
        array = np.load(folder / name, mmap_mode="r", allow_pickle=False)
        require(array.shape == (len(ids), width) and np.isfinite(array).all(), "Invalid fresh matrices")
        part[key] = np.ascontiguousarray(array[valid], dtype=dtype)
    part["cohort"] = {"positive_paid_records": len(ids), "intake_valid": int(valid.sum()),
                      "analytic_rows": int(valid.sum()), "invalid_intake": int((~valid).sum()),
                      "min_loss_date": str(loss[valid].min().date()), "max_loss_date": str(loss[valid].max().date()),
                      "min_opening_date": str(opened[valid].min().date()), "max_opening_date": str(opened[valid].max().date())}
    return part


def issue(run, year, folder, out, receipt):
    require(year in (2025, 2026), "Invalid reporting period")
    require(out != receipt and not out.exists() and not receipt.exists(), "Forecast output already exists")
    doc = frozen(run)
    dev = prior.verify_original()
    part = load_features(folder, year)
    for old_ids in (np.load(run / "training_ids.npy", allow_pickle=False),
                    pd.read_parquet(run / "validation_predictions.parquet", columns=["id"]).id.to_numpy()):
        require(np.intersect1d(part["ids"], old_ids).size == 0, "Fresh IDs overlap historical development")
    _, base = prior.predict_baseline(part, dev, prior.load_baseline())
    frame = predict(part, base, joblib.load(run / "components.joblib"), load_old(),
                    doc["selected_policy"], doc["selected_weight"])
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as directory:
        path = Path(directory) / "predictions.parquet"
        note = Path(directory) / "receipt.json"
        frame.to_parquet(path, index=False)
        require(pd.read_parquet(path).equals(frame), "Forecast readback changed")
        data = {"year": year, "created_utc": hybrid.now(), "feature_only": True, "predictions_sha256": sha(path),
                "model_freeze_sha256": sha(run / "model_freeze.json"), "feature_files_sha256": part["source_sha256"],
                "feature_manifest_sha256": sha(folder / "fresh_manifest.json"),
                "feature_checks_sha256": sha(folder / "feature_checks.json"), "cohort": part["cohort"],
                "columns": frame.columns.tolist(), "raised_rows": int((frame.increment > 0).sum()),
                "lowered_rows": int((frame.increment < 0).sum()), "high_risk_rows": int(frame.high_risk.sum())}
        save_json(note, data)
        os.link(path, out)
        os.link(note, receipt)
    print("Forecast committed", data["predictions_sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    train = actions.add_parser("fit")
    train.add_argument("--run", type=Path, default=HERE / "run_01")
    pred = actions.add_parser("predict")
    pred.add_argument("--run", type=Path, default=HERE / "run_01")
    pred.add_argument("--year", type=int, required=True)
    pred.add_argument("--input-dir", type=Path, required=True)
    pred.add_argument("--out", type=Path, required=True)
    pred.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        if args.action == "fit":
            require(not args.run.exists(), "Choose a fresh run directory")
            with tempfile.TemporaryDirectory(dir=args.run.parent) as scratch:
                stage = Path(scratch) / "run"
                stage.mkdir()
                fit(stage)
                stage.rename(args.run)
        else:
            issue(args.run, args.year, args.input_dir, args.out, args.receipt)


if __name__ == "__main__":
    main()
