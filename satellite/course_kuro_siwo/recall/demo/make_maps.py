"""Render reference labels and frozen boosting and CNN errors on two held-out tiles."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


DEMO = Path(__file__).resolve().parent
RECALL = DEMO.parent
MAPS = DEMO / "maps"
ARMS = {
    "after_only": "spatial_post",
    "before_after": "spatial_paired",
    "paired_cnn": "cnn_paired",
}
COLORS = {
    "unlabeled": "#FFFFFF",
    "land": "#E5E9EC",
    "permanent_water": "#BFDCE5",
    "flood": "#0072B2",
    "missed_flood": "#D55E00",
    "land_false_alarm": "#E69F00",
    "permanent_water_false_alarm": "#AA4499",
}
EXAMPLES = {
    "france": ("492", "Most labeled permanent-water cells among tiles with at least 10% labeled flood."),
    "peru": ("1111010", "Most labeled flood cells among tiles with at least 20% labeled land."),
}


def read_json(path):
    return json.loads(path.read_text())


def check_digest(path, expected):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Frozen input fingerprint differs for {path.name}.")


def choose_tile(region, candidates, tile_ids, labels):
    valid = np.count_nonzero(labels >= 0, axis=(1, 2))
    flood = np.count_nonzero(labels == 2, axis=(1, 2))
    if region == "france":
        eligible = candidates[(valid[candidates] > 0) & (10 * flood[candidates] >= valid[candidates])]
        score = np.count_nonzero(labels == 1, axis=(1, 2))
    else:
        land = np.count_nonzero(labels == 0, axis=(1, 2))
        eligible = candidates[(valid[candidates] > 0) & (5 * land[candidates] >= valid[candidates])]
        score = flood
    if len(eligible) == 0:
        raise ValueError(f"No tile qualifies for the {region} illustration.")
    return min(eligible, key=lambda index: (-score[index], tile_ids[index]))


def confusion_counts(labels, mask):
    return {
        "tp": int(np.count_nonzero((labels == 2) & mask)),
        "fn": int(np.count_nonzero((labels == 2) & ~mask)),
        "fp_land": int(np.count_nonzero((labels == 0) & mask)),
        "fp_permanent": int(np.count_nonzero((labels == 1) & mask)),
    }


def flood_metrics(counts):
    actual = counts["tp"] + counts["fn"]
    union = sum(counts.values())
    return (
        counts["tp"] / actual if actual else None,
        counts["tp"] / union if union else None,
    )


def save_map(path, labels, mask=None):
    colors = np.full(labels.shape, COLORS["unlabeled"], dtype="U7")
    for index, name in enumerate(("land", "permanent_water", "flood")):
        colors[labels == index] = COLORS[name]
    if mask is not None:
        colors[(labels == 2) & ~mask] = COLORS["missed_flood"]
        colors[(labels == 0) & mask] = COLORS["land_false_alarm"]
        colors[(labels == 1) & mask] = COLORS["permanent_water_false_alarm"]
    rgb = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for color in COLORS.values():
        rgb[colors == color] = tuple(bytes.fromhex(color[1:]))
    panel = Image.fromarray(rgb)
    panel.resize((4 * panel.width, 4 * panel.height), resample=Image.Resampling.NEAREST).save(path)


def main():
    forecast_path = RECALL / "results/fresh_forecasts.npz"
    label_path = RECALL / "data/fresh_labels.npz"
    freeze_path = RECALL / "validation_freeze.json"
    roster_path = RECALL / "data/roster.json"
    receipt_path = RECALL / "data/receipt.json"
    issue = read_json(RECALL / "results/fresh_issue.json")
    check_digest(forecast_path, issue["forecast_sha256"])
    check_digest(freeze_path, issue["validation_freeze_sha256"])
    check_digest(receipt_path, issue["fresh_data_receipt_sha256"])
    receipt = read_json(receipt_path)
    check_digest(label_path, receipt["files"][label_path.name])
    check_digest(roster_path, receipt["files"][roster_path.name])
    roster = {row["tile_id"]: row for row in read_json(roster_path)["tiles"]}
    freeze = read_json(freeze_path)
    cutoffs = {arm: freeze["arms"][arm]["threshold"] for arm in ARMS.values()}
    with np.load(forecast_path, allow_pickle=False) as forecasts, np.load(label_path, allow_pickle=False) as truth:
        tile_ids, events = forecasts["tile_id"], forecasts["event"].astype(str)
        labels = truth["y"]
        if (
            not np.array_equal(tile_ids, truth["tile_id"])
            or labels.shape != forecasts["support"].shape
            or np.any((labels >= 0) & ~forecasts["support"])
        ):
            raise ValueError("Reference labels and forecast tiles are inconsistent.")
        masks = {}
        for mode, arm in ARMS.items():
            threshold = cutoffs[arm]
            if threshold != issue["thresholds"][arm]:
                raise ValueError(f"{arm} cutoff differs from the prediction issue receipt.")
            masks[mode] = forecasts[arm] >= np.float32(threshold)

    with (RECALL / "results/test_by_event.csv").open() as source:
        event_rows = {(row["arm"], row["event"]): row for row in csv.DictReader(source)}
    MAPS.mkdir(exist_ok=True)
    summary = {}
    for region, (event, selection) in EXAMPLES.items():
        candidates = np.flatnonzero(events == event)
        index = choose_tile(region, candidates, tile_ids, labels)
        panel_labels = labels[index]
        row = roster[tile_ids[index]]
        entry = {
            "event": event,
            "event_date": row["event_date"],
            "tile_id": str(tile_ids[index]),
            "selection": selection,
            "n_event_tiles": int(candidates.size),
            "tile_reference_cells": {
                name: int(np.count_nonzero(panel_labels == index))
                for index, name in enumerate(("land", "permanent_water", "flood"))
            },
            "predictions": {},
        }
        save_map(MAPS / f"{region}_reference.png", panel_labels)
        for mode, arm in ARMS.items():
            pooled = confusion_counts(labels[candidates], masks[mode][candidates])
            event_row = event_rows[arm, event]
            if any(pooled[key] != int(event_row[key]) for key in pooled):
                raise ValueError(f"{event}, {arm} event counts differ from the scored results.")
            event_recall, event_iou = flood_metrics(pooled)
            if (event_recall, event_iou) != (float(event_row["flood_recall"]), float(event_row["flood_iou"])):
                raise ValueError(f"{event}, {arm} event metrics differ from the scored results.")
            panel_mask = masks[mode][index]
            tile_counts = confusion_counts(panel_labels, panel_mask)
            tile_recall, tile_iou = flood_metrics(tile_counts)
            save_map(MAPS / f"{region}_{mode}.png", panel_labels, panel_mask)
            entry["predictions"][mode] = {
                "arm": arm,
                "threshold": cutoffs[arm],
                "tile_counts": tile_counts,
                "tile_recall": tile_recall,
                "tile_iou": tile_iou,
                "event_counts": pooled,
                "event_recall": event_recall,
                "event_iou": event_iou,
            }
        summary[region] = entry
    (MAPS / "maps.json").write_text(json.dumps({"colors": COLORS, "examples": summary}, indent=2) + "\n")


if __name__ == "__main__":
    main()
