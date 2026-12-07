"""Freeze four forecasts on fresh flood activations and then score their masks."""
from argparse import ArgumentParser
from collections import Counter
import csv
from datetime import date, datetime
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from multiclass.compare import event_ids, freeze as comparator_freeze, report_rows
from recall.run import check, digest, index_of, jread, metrics, now, save_npz, spatial_cube, summarize, write_json

DATA = HERE / "fresh_data"
RADAR = DATA / "tiles.npz"
LABELS = DATA / "labels.npz"
ROSTER = DATA / "roster.json"
RADAR_RECEIPT = DATA / "radar_receipt.json"
REFERENCE_RECEIPT = DATA / "receipt.json"
OUTPUT = HERE / "results"
FORECASTS = OUTPUT / "forecasts.npz"
ISSUE = OUTPUT / "issue.json"
WEIGHTED_FREEZE = HERE / "model/freeze.json"
UNWEIGHTED_FREEZE = ROOT / "multiclass/model/freeze.json"
COMPARATORS_FREEZE = ROOT / "recall/validation_freeze.json"
ARMS = ("spatial_paired", "cnn_paired", "cnn_three_class", "cnn_weighted")


def freeze():
    _, cutoffs = comparator_freeze()
    record = jread(WEIGHTED_FREEZE)
    for path, key in (
        (HERE / "model/checkpoint.pt", "checkpoint_sha256"),
        (HERE / "protocol.json", "protocol_sha256"),
        (HERE / "train_weighted.py", "training_source_sha256"),
        (ROOT / "data/tiles.npz", "data_sha256"),
        (COMPARATORS_FREEZE, "comparator_validation_freeze_sha256"),
        (UNWEIGHTED_FREEZE, "unweighted_freeze_sha256"),
    ):
        check(path, record[key])
    target = jread(COMPARATORS_FREEZE)["target_recall"]
    cutoff = record["metadata"]["recall_cutoff"]
    if (record["test_labels_read"] is not False or record["validation_recall_target"] != target
            or record["validation_metrics"]["equal_event_recall"] < target - 1e-12
            or not 0 <= cutoff <= 1):
        raise ValueError("Weighted model must meet the original recall target on validation only.")
    return record, {**cutoffs, "cnn_weighted": cutoff}


def verify_roster(receipt, ids, events):
    check(ROSTER, receipt["files"][ROSTER.name])
    roster = jread(ROSTER)
    sources = roster["source_tiles"]
    if (len({row["tile"] for row in sources}) != len(sources)
            or Counter(events.tolist()) != receipt["event_counts"]
            or set(events) != {row["event"] for row in sources}):
        raise ValueError("Radar crop IDs or activation counts differ from the frozen roster.")
    crop_events = {f"{row['tile']}_r{top}_c{left}": row["event"] for row in sources
                   for top, left in roster["native_crops"]}
    if any(crop_events.get(tile) != event for tile, event in zip(ids, events, strict=True)):
        raise ValueError("A crop is absent from its frozen source and activation.")

    kuro = jread(ROOT / "data/receipt.json")["tiles"] + jread(ROOT / "recall/data/roster.json")["tiles"]
    previous = jread(ROOT / "multiclass/fresh_data/roster.json")["source_tiles"]
    prior_floods = event_ids(str(row["event"]) for row in kuro + previous)
    prior_geoids = {str(row["tile"]) for row in previous}
    actual_floods = event_ids(events)
    if actual_floods & prior_floods or len(actual_floods) != len(set(events)):
        raise ValueError("A flood activation overlaps the previous project cohorts.")
    prior_tiles = {str(row[key]) for row in kuro for key in ("tile_id", "grid_id") if key in row}
    if set(ids) & (prior_tiles | prior_geoids) or {row["tile"] for row in sources} & prior_geoids:
        raise ValueError("An input repeats a previous source tile.")
    latest_kuro = max(date.fromisoformat(row["event_date"][:10]) for row in kuro)
    evaluated_dates = {date.fromisoformat(row["event_time"][:10]) for row in previous}
    event_dates = {}
    for row in sources:
        event_date = date.fromisoformat(row["event_time"][:10])
        before = date.fromisoformat(row["pre_time"][:10])
        after = date.fromisoformat(row["post_time"][:10])
        if not before < event_date <= after:
            raise ValueError(f"Radar dates do not bracket activation {row['event']}.")
        if event_date <= latest_kuro or event_date in evaluated_dates:
            raise ValueError(f"Event date for {row['event']} overlaps the previous cohorts.")
        event_dates.setdefault(row["event"], set()).add(event_date.isoformat())
    for filename in ("qa.json", "input_grids.json"):
        check(DATA / filename, receipt["files"][filename])
    geographic = jread(DATA / "qa.json")
    if (receipt["labels_decoded"] is not False or receipt["prior_activation_overlap"] != []
            or receipt["geographic_overlap"] != [] or geographic["possible_overlap"] != []
            or geographic["labels_decoded"] is not False
            or {row["tile"] for row in geographic["external_parent_footprints"]} != {row["tile"] for row in sources}):
        raise ValueError("The radar acquisition lacks a clean pre-label geographic screen.")
    return {event: sorted(days) for event, days in event_dates.items()}


def issue():
    training, cutoffs = freeze()
    if ISSUE.exists():
        raise ValueError(f"Forecasts are already frozen at {ISSUE}.")
    receipt = jread(RADAR_RECEIPT)
    check(RADAR, receipt["files"][RADAR.name])
    if LABELS.exists() or REFERENCE_RECEIPT.exists():
        raise ValueError("Stage paired radar and issue forecasts before preparing reference masks.")
    with np.load(RADAR, allow_pickle=False) as source:
        if set(source.files) != {"x", "tile_id", "event"}:
            raise ValueError("Inference archive must contain only the paired radar and its IDs.")
        x, ids, events = source["x"], source["tile_id"].astype(str), source["event"].astype(str)
    if (ids.ndim != 1 or events.shape != ids.shape or x.shape != (len(ids), 4, 112, 112)
            or len(set(ids)) != len(ids) or len(set(events)) < 2):
        raise ValueError("Expected distinct radar crops covering multiple held-out events.")
    dates = verify_roster(receipt, ids, events)
    support = np.isfinite(x).all(axis=1)
    if any(not support[events == event].any() for event in dates):
        raise ValueError("Each held-out event needs common before/after radar coverage.")

    with TemporaryDirectory() as temporary:
        scratch = Path(temporary)
        np.save(scratch / "radar.npy", x)
        subprocess.run([sys.executable, str(HERE / "infer_neural.py"), temporary], check=True)
        scores = {arm: np.load(scratch / f"{arm}.npy", allow_pickle=False) for arm in ARMS[1:]}

    import baselines
    from threadpoolctl import threadpool_limits

    artifact = baselines.load_artifact(ROOT / "baselines")
    with threadpool_limits(limits=2):
        scores["spatial_paired"] = spatial_cube(
            x, "spatial_paired", artifact["models"]["spatial_paired"], baselines
        )
    for arm, prediction in scores.items():
        if prediction.shape != support.shape:
            raise ValueError(f"{arm} used a different radar grid.")
        valid = prediction[support]
        if not np.isfinite(valid).all() or not np.all((0 <= valid) & (valid <= 1)):
            raise ValueError(f"{arm} gave invalid probabilities on shared radar support.")
        scores[arm] = np.where(support, prediction, np.nan)
    if LABELS.exists() or REFERENCE_RECEIPT.exists():
        raise ValueError("Reference masks appeared while forecasts were being generated.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_npz(FORECASTS, tile_id=ids, event=events, support=support, **scores)
    write_json(ISSUE, {
        "issued_utc": now(), "model_frozen_utc": training["frozen_utc"],
        "thresholds": cutoffs, "events": dates, "tiles": len(ids),
        "input_sha256": digest(RADAR), "roster_sha256": digest(ROSTER),
        "radar_receipt_sha256": digest(RADAR_RECEIPT),
        "weighted_freeze_sha256": digest(WEIGHTED_FREEZE),
        "unweighted_freeze_sha256": digest(UNWEIGHTED_FREEZE),
        "comparators_freeze_sha256": digest(COMPARATORS_FREEZE),
        "scoring_sha256": digest(Path(__file__)),
        "inference_sha256": digest(HERE / "infer_neural.py"),
        "forecast_sha256": digest(FORECASTS), "test_labels_read": False,
    })
    print(f"Locked four model forecasts across {len(ids)} radar crops and {len(dates)} fresh activations.")


def summarize_arm(y, events, scores, threshold):
    if np.any(y == 2):
        return summarize(y, events, scores, threshold)
    # Deterministic sampling can yield no reference flood. The false alarms still count.
    mask = scores >= np.float32(threshold)
    pooled = metrics(y, mask)
    event_rows = []
    for event in sorted(set(events)):
        use = events == event
        row = metrics(y[use], mask[use])
        count = int(np.count_nonzero(y[use] == 0))
        event_rows.append({"event": event, "event_name": event, "tiles": int(use.sum()), **row,
                           "land_pixels": count, "land_fpr": row["fp_land"] / count if count else None})
    count = int(np.count_nonzero(y == 0))
    pooled.update(land_pixels=count, land_fpr=pooled["fp_land"] / count if count else None)
    return {"equal_event_iou": None, "equal_event_recall": None, "events_with_flood": 0,
            "pooled": pooled, "by_event": event_rows}


def comparison_deltas(results):
    """Report weighted minus comparator using identical sample denominators."""
    def fields(result):
        pooled = result["pooled"]
        return {
            "mean_iou": result["equal_event_iou"], "mean_recall": result["equal_event_recall"],
            "missed_flood": pooled["fn"], "land_false_alarms": pooled["fp_land"],
            "permanent_water_false_alarms": pooled["fp_permanent"],
            "land_fpr": pooled["land_fpr"], "permanent_water_fpr": pooled["permanent_water_fpr"],
        }
    weighted = fields(results["cnn_weighted"])
    deltas = {}
    for arm in ARMS[:-1]:
        reference = fields(results[arm])
        deltas[arm] = {key: value - reference[key] if value is not None and reference[key] is not None else None
                       for key, value in weighted.items()}
    return deltas


def score():
    training, cutoffs = freeze()
    record = jread(ISSUE)
    for path, key in (
        (FORECASTS, "forecast_sha256"), (RADAR, "input_sha256"), (ROSTER, "roster_sha256"),
        (RADAR_RECEIPT, "radar_receipt_sha256"), (WEIGHTED_FREEZE, "weighted_freeze_sha256"),
        (UNWEIGHTED_FREEZE, "unweighted_freeze_sha256"), (COMPARATORS_FREEZE, "comparators_freeze_sha256"),
        (Path(__file__), "scoring_sha256"), (HERE / "infer_neural.py", "inference_sha256"),
    ):
        check(path, record[key])
    if (record["test_labels_read"] is not False or record["thresholds"] != cutoffs
            or record["model_frozen_utc"] != training["frozen_utc"]
            or datetime.fromisoformat(record["issued_utc"]) < datetime.fromisoformat(training["frozen_utc"])):
        raise ValueError("Model and forecast receipts do not match the validation freeze.")
    receipt = jread(REFERENCE_RECEIPT)
    if (receipt["labels_decoded"] is not True or receipt["issue_sha256"] != digest(ISSUE)
            or receipt["radar_receipt_sha256"] != record["radar_receipt_sha256"]
            or datetime.fromisoformat(receipt["created_utc"]) < datetime.fromisoformat(record["issued_utc"])):
        raise ValueError("Reference preparation did not follow this exact forecast issue.")
    for path, key in ((RADAR, "input_sha256"), (ROSTER, "roster_sha256")):
        if receipt["files"][path.name] != record[key]:
            raise ValueError(f"Reference receipt belongs to a different radar or roster: {path.name}.")
    check(LABELS, receipt["files"][LABELS.name])
    results = {}
    coverage = []
    with np.load(FORECASTS, allow_pickle=False) as issued, np.load(LABELS, allow_pickle=False) as labels:
        events = issued["event"].astype(str)
        order = index_of(labels["tile_id"], issued["tile_id"])
        y = labels["y"][order]
        support = issued["support"]
        if (not np.array_equal(labels["event"][order].astype(str), events)
                or y.shape != support.shape or not np.isin(y, [-1, 0, 1, 2]).all()
                or np.any((y >= 0) & ~support)):
            raise ValueError("Reference masks differ from the issued shared radar grid or event IDs.")
        for event, dates in sorted(record["events"].items()):
            use = events == event
            count = int(use.sum())
            if count != receipt["event_counts"][event]:
                raise ValueError("Reference receipt activation counts differ from issued forecasts.")
            coverage.append({
                "event": event, "event_date_first": dates[0], "event_date_last": dates[-1], "tiles": count,
                "paired_support_cells": int(support[use].sum()),
                "labeled_cells": int((y[use] >= 0).sum()),
                "positive_flood_cells": int((y[use] == 2).sum()),
            })
        for arm in ARMS:
            results[arm] = summarize_arm(y, events, issued[arm], cutoffs[arm])
            results[arm]["threshold"] = cutoffs[arm]

    target = training["validation_recall_target"]
    comparison, by_event = report_rows(results, target, receipt.get("regions", {}))
    for name, rows in (("comparison.csv", comparison), ("by_event.csv", by_event), ("event_coverage.csv", coverage)):
        with (OUTPUT / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(OUTPUT / "summary.json", {
        "scored_utc": now(), "issue_sha256": digest(ISSUE), "labels_sha256": digest(LABELS),
        "event_dates": record["events"], "tiles": record["tiles"], "target_recall": target,
        "event_coverage": coverage, "publisher": receipt.get("publisher"),
        "source_revision": receipt.get("revision"), "attribution": receipt.get("attribution"),
        "interpretation": "Activations held out whole. Metrics describe the scored paired-radar crop footprint, using the new publisher's labels.",
        "results": results, "weighted_minus_comparator": comparison_deltas(results),
    })
    print(f"Scored {len(results)} frozen models across {len(coverage)} fresh activations.")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("issue", "score"))
    {"issue": issue, "score": score}[cli.parse_args().phase]()
