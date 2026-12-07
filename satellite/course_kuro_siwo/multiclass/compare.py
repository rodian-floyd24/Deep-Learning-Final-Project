"""Issue forecasts without labels, then score the three paired radar models."""
from argparse import ArgumentParser
from collections import Counter
import csv
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from recall.run import check, digest, index_of, jread, now, save_npz, spatial_cube, summarize, validate_freeze, write_json

MODEL = HERE / "model"
MODEL_FREEZE = MODEL / "freeze.json"
CHECKPOINT = MODEL / "checkpoint.pt"
PROTOCOL = HERE / "protocol.json"
ORIGINAL = ROOT / "data/tiles.npz"
RECALL = ROOT / "recall"
PREVIOUS_ISSUE = RECALL / "results/fresh_issue.json"
PREVIOUS_OUTPUT = RECALL / "results/fresh_forecasts.npz"
ARMS = ("spatial_paired", "cnn_paired", "cnn_three_class")
PRIMARY_COHORT = HERE / "primary_cohort.json"


def freeze():
    record = jread(MODEL_FREEZE)
    check(CHECKPOINT, record["checkpoint_sha256"])
    check(ORIGINAL, record["data_sha256"])
    check(PROTOCOL, record["protocol_sha256"])
    check(RECALL / "run.py", record["scoring_implementation_sha256"])
    check(HERE / "train.py", record["training_source_sha256"])
    check(ROOT / "cnn.py", record["original_cnn_source_sha256"])
    reference = validate_freeze()
    if record["test_labels_read"] is not False or record["validation_recall_target"] != reference["target_recall"]:
        raise ValueError("All cutoffs must use the original validation target alone.")
    cutoffs = {
        "spatial_paired": reference["arms"]["spatial_paired"]["threshold"],
        "cnn_paired": reference["arms"]["cnn_paired"]["threshold"],
        "cnn_three_class": record["metadata"]["recall_cutoff"],
    }
    return record, cutoffs


def data_contract(cohort):
    if cohort == "fresh":
        base = HERE / "fresh_data"
        return base / "tiles.npz", base / "labels.npz", base / "receipt.json"
    base = RECALL / "data"
    return base / "fresh_tiles.npz", base / "fresh_labels.npz", base / "receipt.json"


def event_ids(events):
    return {key.upper().removeprefix("EMSR") for key in events}


def verify_fresh_roster(data_receipt, receipt, events, ids):
    roster_path = data_receipt.with_name("roster.json")
    check(roster_path, receipt["files"][roster_path.name])
    roster = jread(roster_path)
    sources = roster["source_tiles"]
    if (Counter(events.tolist()) != receipt["event_counts"]
            or set(events) != {row["event"] for row in sources}):
        raise ValueError("Issued cohort differs from the external activation roster.")
    previous = jread(ROOT / "data/receipt.json")["tiles"] + jread(RECALL / "data/roster.json")["tiles"]
    previous_latest = max(row["event_date"][:10] for row in previous)
    if (any(row["event_time"][:10] <= previous_latest for row in sources)
            or event_ids(events) & event_ids(str(row["event"]) for row in previous)):
        raise ValueError("An external activation or event date overlaps the prior evaluation cohorts.")
    if len(ids) != sum(receipt["event_counts"].values()):
        raise ValueError("External radar archive size differs from its cohort receipt.")


def issue(cohort):
    _, cutoffs = freeze()
    x_path, _, data_receipt = data_contract(cohort)
    receipt = jread(data_receipt)
    check(x_path, receipt["files"][x_path.name])
    with np.load(x_path, allow_pickle=False) as source:
        if "y" in source.files:
            raise ValueError("Inference archive contains reference outcomes.")
        x, ids, event = source["x"], source["tile_id"].astype(str), source["event"].astype(str)
    if x.shape != (len(ids), 4, 112, 112) or event.shape != ids.shape or len(set(ids)) != len(ids):
        raise ValueError("Invalid radar archive or duplicate tiles.")
    if len(set(event)) < 2:
        raise ValueError("The comparison needs multiple held-out whole flood events.")
    with np.load(ORIGINAL, allow_pickle=False) as source:
        if event_ids(event) & event_ids(source["event"].astype(str)) or set(ids) & set(source["tile_id"].astype(str)):
            raise ValueError("The new cohort contains original development or test tiles/events.")
    previous = jread(PREVIOUS_ISSUE)
    if cohort == "fresh":
        verify_fresh_roster(data_receipt, receipt, event, ids)
        check(PREVIOUS_OUTPUT, previous["forecast_sha256"])
        with np.load(PREVIOUS_OUTPUT, allow_pickle=False) as prior:
            if event_ids(event) & event_ids(prior["event"].astype(str)) or set(ids) & set(prior["tile_id"].astype(str)):
                raise ValueError("Prior recall-test events cannot serve as fresh confirmation.")
    output = HERE / "results" / cohort
    output.mkdir(parents=True, exist_ok=True)
    if (output / "issue.json").exists():
        raise ValueError(f"Forecasts are already frozen at {output}.")
    support = np.isfinite(x).all(axis=1)
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        np.save(scratch / "radar.npy", x)
        command = [sys.executable, str(HERE / "infer_neural.py"), tmp, str(CHECKPOINT)]
        if cohort == "fresh":
            command.append("--include-binary")
        subprocess.run(command, check=True)
        scores = {"cnn_three_class": np.load(scratch / "cnn_three_class.npy", allow_pickle=False)}
        if cohort == "fresh":
            scores["cnn_paired"] = np.load(scratch / "cnn_paired.npy", allow_pickle=False)
    if cohort == "fresh":
        import baselines
        from threadpoolctl import threadpool_limits

        artifact = baselines.load_artifact(ROOT / "baselines")
        with threadpool_limits(limits=2):
            scores["spatial_paired"] = spatial_cube(x, "spatial_paired", artifact["models"]["spatial_paired"], baselines)
    else:
        check(PREVIOUS_OUTPUT, previous["forecast_sha256"])
        with np.load(PREVIOUS_OUTPUT, allow_pickle=False) as prior:
            order = index_of(prior["tile_id"], ids)
            if not np.array_equal(prior["event"][order], event) or not np.array_equal(prior["support"][order], support):
                raise ValueError("Replay grid or event assignments differ from the frozen issue.")
            scores.update({arm: prior[arm][order] for arm in ARMS[:2]})
        for arm in ARMS[:2]:
            if cutoffs[arm] != previous["thresholds"][arm]:
                raise ValueError("A frozen comparator cutoff changed.")
    for arm, prediction in scores.items():
        if prediction.shape != support.shape or not np.isfinite(prediction[support]).all():
            raise ValueError(f"{arm} gave invalid scores on the common radar footprint.")
        scores[arm] = np.where(support, prediction, np.nan)
    path = output / "forecasts.npz"
    save_npz(path, tile_id=ids, event=event, support=support, **scores)
    write_json(output / "issue.json", {
        "issued_utc": now(), "cohort": cohort, "tiles": len(ids), "events": sorted(set(event)),
        "thresholds": cutoffs, "three_class_freeze_sha256": digest(MODEL_FREEZE),
        "comparators_freeze_sha256": digest(RECALL / "validation_freeze.json"),
        "input_sha256": digest(x_path), "data_receipt_sha256": digest(data_receipt),
        "forecast_sha256": digest(path), "test_labels_read": False,
    })
    print(f"Locked three model forecasts for {len(ids)} tiles across {len(set(event))} floods ({cohort}).")


def report_rows(results, target, regions):
    fields = []
    event_rows = []
    for arm, result in results.items():
        failed = []
        for entry in result["by_event"]:
            if entry["flood_recall"] is not None and entry["flood_recall"] < target:
                failed.append(entry["event"])
            entry["event_name"] = regions.get(entry["event"], entry["event_name"])
            event_rows.append({"arm": arm, **entry})
        result["events_below_recall_target"] = failed
        fields.append({
            "arm": arm, "cutoff": result["threshold"], "mean_recall": result["equal_event_recall"],
            "mean_iou": result["equal_event_iou"], "below_80pct_events": len(failed), **result["pooled"],
        })
    return fields, event_rows


def score(cohort):
    training, cutoffs = freeze()
    x_path, label_path, data_receipt = data_contract(cohort)
    output = HERE / "results" / cohort
    record_path = output / "issue.json"
    record = jread(record_path)
    forecasts = output / "forecasts.npz"
    for path, key in ((forecasts, "forecast_sha256"), (x_path, "input_sha256"),
                      (data_receipt, "data_receipt_sha256"), (MODEL_FREEZE, "three_class_freeze_sha256"),
                      (RECALL / "validation_freeze.json", "comparators_freeze_sha256")):
        check(path, record[key])
    if (record["cohort"] != cohort or record["test_labels_read"] is not False or record["thresholds"] != cutoffs
            or datetime.fromisoformat(record["issued_utc"]) < datetime.fromisoformat(training["frozen_utc"])):
        raise ValueError("Model and forecast freeze receipts do not match.")
    dataset = jread(data_receipt)
    check(label_path, dataset["files"][label_path.name])
    regions = dataset.get("regions", {})
    results = {}
    primary_results = {}
    excluded = []
    if cohort == "fresh":
        selection = jread(PRIMARY_COHORT)
        check(data_receipt.with_name("qa.json"), selection["source_qa_sha256"])
        excluded = selection["excluded_activations"]
        if (selection["model_scores_or_reference_outcomes_used"] is not False
                or not set(excluded).issubset(record["events"])):
            raise ValueError("Invalid pre-scoring exclusion of overlapping terrain.")
    with np.load(forecasts, allow_pickle=False) as issued, np.load(label_path, allow_pickle=False) as labels:
        event = issued["event"].astype(str)
        order = index_of(labels["tile_id"], issued["tile_id"])
        y = labels["y"][order]
        if ("event" in labels.files and not np.array_equal(labels["event"][order].astype(str), event)
                or y.shape != issued["support"].shape or not np.isin(y, [-1, 0, 1, 2]).all()
                or np.any((y >= 0) & ~issued["support"])):
            raise ValueError("References do not match the common model grid and activation IDs.")
        primary = ~np.isin(event, excluded)
        for arm in ARMS:
            arm_scores = issued[arm]
            summary = summarize(y, event, arm_scores, cutoffs[arm])
            summary["threshold"] = cutoffs[arm]
            results[arm] = summary
            if excluded:
                checked = summarize(y[primary], event[primary], arm_scores[primary], cutoffs[arm])
                checked["threshold"] = cutoffs[arm]
                primary_results[arm] = checked
    target = training["validation_recall_target"]
    comparison, event_rows = report_rows(results, target, regions)
    tables = [("comparison.csv", comparison), ("by_event.csv", event_rows)]
    primary_summary = {}
    if primary_results:
        primary_comparison, primary_events = report_rows(primary_results, target, regions)
        tables.extend([("primary_comparison.csv", primary_comparison), ("primary_by_event.csv", primary_events)])
        primary_summary = {
            "primary_cohort": {
                "selection_sha256": digest(PRIMARY_COHORT), "events": sorted(set(event[primary])),
                "tiles": int(primary.sum()), "excluded_events": excluded, "results": primary_results,
            },
        }
    for filename, rows in tables:
        with (output / filename).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(output / "summary.json", {
        "scored_utc": now(), "cohort": cohort, "reuses_previously_scored_floods": cohort == "replay",
        "tiles": record["tiles"], "events": record["events"], "target": target,
        "issue_sha256": digest(record_path), "labels_sha256": digest(label_path), "results": results,
        **primary_summary,
    })
    print(f"Scored {len(results)} frozen models on {len(set(event))} floods ({cohort}).")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("issue", "score"))
    cli.add_argument("--cohort", choices=("fresh", "replay"), default="fresh")
    args = cli.parse_args()
    {"issue": issue, "score": score}[args.phase](args.cohort)
