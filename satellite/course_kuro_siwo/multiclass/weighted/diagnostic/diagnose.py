"""Diagnose paired CNN errors on the already-scored primary GEOID-Flood cohort."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MULTICLASS = ROOT / "multiclass"
RESULTS = MULTICLASS / "results/fresh"
DATA = MULTICLASS / "fresh_data"
ARMS = ("cnn_paired", "cnn_three_class")
CLASSES = ("dry_land", "permanent_water", "new_flood")
TRANSITIONS = ("neither", "three_class_only", "binary_only", "both")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Fingerprint differs for {path}")


def rates(y, event, positive):
    eligible = sorted(set(event[np.any(y == 2, axis=(1, 2))]))
    recall = [np.mean(positive[event == name][y[event == name] == 2]) for name in eligible]
    return {
        "equal_event_recall": float(np.mean(recall)),
        "pooled_recall": float(np.mean(positive[y == 2])),
        "missed_cells": int(np.count_nonzero((y == 2) & ~positive)),
        "land_false_positives": int(np.count_nonzero((y == 0) & positive)),
        "land_false_alarm_rate": float(np.mean(positive[y == 0])),
        "permanent_water_false_positives": int(np.count_nonzero((y == 1) & positive)),
        "permanent_water_false_alarm_rate": float(np.mean(positive[y == 1])),
    }


def transitions(y, transition):
    return {
        name: {term: int(count) for term, count in zip(
            TRANSITIONS, np.bincount(transition[y == cls], minlength=4), strict=True,
        )}
        for cls, name in enumerate(CLASSES)
    }


def auc(positive, negative):
    negative = np.sort(negative)
    left = np.searchsorted(negative, positive, side="left")
    right = np.searchsorted(negative, positive, side="right")
    return float(np.mean((left + right) / (2 * negative.size)))


def score_diagnostics(y, score):
    distributions = {
        name: [float(value) for value in np.quantile(score[y == cls], [0.1, 0.5, 0.9])]
        for cls, name in enumerate(CLASSES)
    }
    flood = score[y == 2]
    ranking = {f"flood_vs_{name}": auc(flood, score[y == cls]) for cls, name in enumerate(CLASSES[:2])}
    return {"score_quantiles_10_50_90": distributions, "pooled_auc": ranking}


def water_separation_by_event(y, event, scores):
    rows = {}
    for name in sorted(set(event)):
        use = event == name
        truth = y[use]
        flood, water = truth == 2, truth == 1
        if flood.any() and water.any():
            rows[name] = {
                "flood_cells": int(flood.sum()),
                "permanent_water_cells": int(water.sum()),
                **{arm: auc(score[use][flood], score[use][water])
                   for arm, score in zip(ARMS, scores, strict=True)},
            }
    return rows


def cutoff_for_false_positive_cap(negative_scores, cap):
    scores, counts = np.unique(negative_scores, return_counts=True)
    above = np.cumsum(counts[::-1], dtype=np.int64)[::-1]
    qualified = np.flatnonzero(above <= cap)
    if not qualified.size:
        return np.nextafter(scores[-1], np.float32(np.inf))
    return scores[qualified[0]]


def full_class_diagnostics(y, probability, masks):
    probabilities = np.moveaxis(probability, 1, -1)
    hardest_class = probabilities.argmax(axis=-1)
    binary, three = masks
    groups = {
        "all_reference_new_flood": y == 2,
        "all_reference_permanent_water": y == 1,
        "flood_missed_by_three_class": (y == 2) & ~three,
        "newly_missed_flood": (y == 2) & binary & ~three,
        "permanent_water_flagged_by_three_class": (y == 1) & three,
        "newly_flagged_permanent_water": (y == 1) & ~binary & three,
    }
    rows = {}
    for name, group in groups.items():
        count = np.bincount(hardest_class[group], minlength=3)
        rows[name] = {
            "cells": int(group.sum()),
            "highest_score_class": dict(zip(CLASSES, map(int, count), strict=True)),
            "median_score_by_class": dict(zip(CLASSES, map(float, np.median(probabilities[group], axis=0)), strict=True)),
        }
    return rows


def probabilities_and_validation(trace, event, ids, cutoffs, issue, receipt):
    # Keep native Torch work in this analysis. The module does not load LightGBM.
    sys.path.insert(0, str(MULTICLASS))
    import torch
    from train import ThreeClassUNet, cnn

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    weights = MULTICLASS / "model/checkpoint.pt"
    freeze_path = MULTICLASS / "model/freeze.json"
    check(freeze_path, issue["three_class_freeze_sha256"])
    freeze = read(freeze_path)
    check(weights, freeze["checkpoint_sha256"])
    state = torch.load(weights, weights_only=True, map_location="cpu")
    metadata = state["metadata"]
    if metadata["classes"] != list(CLASSES):
        raise ValueError("Three-class checkpoint order differs.")
    model = ThreeClassUNet().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(state["model"])

    def probabilities(x):
        prepared = cnn.prepared(x, metadata)
        result = []
        for start in range(0, len(x), 8):
            radar = torch.from_numpy(prepared[start:start + 8]).contiguous(memory_format=torch.channels_last)
            result.append(model(radar).softmax(dim=1).numpy())
        return np.concatenate(result)

    x_path = DATA / "tiles.npz"
    check(x_path, receipt["files"]["tiles.npz"])
    with np.load(x_path, allow_pickle=False) as data, torch.inference_mode():
        if not np.array_equal(data["tile_id"], ids) or not np.array_equal(data["event"], event):
            raise ValueError("Issued inputs have different tile keys or event membership.")
        external = probabilities(data["x"])
    error = np.nanmax(np.abs(external[:, 2] - trace))
    if error > 1e-6:
        raise ValueError("Class scores do not reproduce the frozen issue within tolerance.")
    if not np.array_equal((external[:, 2] >= cutoffs[1])[np.isfinite(trace)],
                          (trace >= cutoffs[1])[np.isfinite(trace)]):
        raise ValueError("Recomputed class probabilities change a frozen label.")

    binary_path = ROOT / "cnn/paired/checkpoint.pt"
    binary_spec = read(ROOT / "issued_models.json")["cnn_paired"]
    check(binary_path, binary_spec["sha256"]["checkpoint"])
    binary, binary_metadata = cnn.load_checkpoint(binary_path)
    original = ROOT / "data/tiles.npz"
    check(original, freeze["data_sha256"])
    with np.load(original, allow_pickle=False) as source, torch.inference_mode():
        keep = source["split"] == "validation"
        val_x, val_y = source["x"][keep], source["y"][keep]
        val_event = source["event"][keep]
        validation_scores = [cnn.predict_array(val_x, binary, binary_metadata), probabilities(val_x)[:, 2]]
    val = {
        arm: {
            **rates(val_y, val_event, scores >= cutoff),
            **score_diagnostics(val_y, scores),
        }
        for arm, cutoff, scores in zip(ARMS, cutoffs, validation_scores, strict=True)
    }
    return external, float(error), val


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--scores-only", action="store_true", help="Skip Torch checkpoint and class-channel diagnostics.")
    args = cli.parse_args()
    sys.path.insert(0, str(ROOT))
    from recall.run import cutoff_for_target

    summary, issue, data_receipt = read(RESULTS / "summary.json"), read(RESULTS / "issue.json"), read(DATA / "receipt.json")
    check(RESULTS / "issue.json", summary["issue_sha256"])
    check(RESULTS / "forecasts.npz", issue["forecast_sha256"])
    check(MULTICLASS / "primary_cohort.json", summary["primary_cohort"]["selection_sha256"])
    check(DATA / "labels.npz", data_receipt["files"]["labels.npz"])
    check(DATA / "labels.npz", summary["labels_sha256"])
    cutoffs = tuple(np.float32(issue["thresholds"][arm]) for arm in ARMS)
    with np.load(RESULTS / "forecasts.npz", allow_pickle=False) as issued, np.load(DATA / "labels.npz", allow_pickle=False) as labels:
        ids, full_event = issued["tile_id"], issued["event"]
        if (not np.array_equal(ids, labels["tile_id"]) or not np.array_equal(full_event, labels["event"])
                or not np.all(issued["support"][labels["y"] >= 0])):
            raise ValueError("Reference and prediction grids differ.")
        keep = np.isin(full_event, summary["primary_cohort"]["events"])
        event, y = full_event[keep], labels["y"][keep]
        full_scores = [issued[arm] for arm in ARMS]
        scores = [score[keep] for score in full_scores]

    masks = [score >= cutoff for score, cutoff in zip(scores, cutoffs, strict=True)]
    index = 2 * masks[0] + masks[1]
    frozen = {arm: rates(y, event, mask) for arm, mask in zip(ARMS, masks, strict=True)}
    for arm, metrics in frozen.items():
        original = summary["primary_cohort"]["results"][arm]
        if (not np.isclose(metrics["equal_event_recall"], original["equal_event_recall"])
                or [metrics[key] for key in ("missed_cells", "land_false_positives", "permanent_water_false_positives")]
                != [original["pooled"][key] for key in ("fn", "fp_land", "fp_permanent")]):
            raise ValueError(f"Could not reproduce frozen primary counts for {arm}.")

    binary = frozen[ARMS[0]]
    recall_cutoff = cutoff_for_target(y, event, scores[1], binary["equal_event_recall"])
    fpr_cutoff = cutoff_for_false_positive_cap(
        scores[1][y == 1], binary["permanent_water_false_positives"],
    )
    result = {
        "cohort": "Previously evaluated primary 2026 GEOID-Flood activations. Diagnostic only.",
        "primary_events": sorted(set(event)),
        "tiles": int(len(y)),
        "frozen_cutoffs": {arm: float(cutoff) for arm, cutoff in zip(ARMS, cutoffs, strict=True)},
        "frozen": frozen,
        "cell_transitions": transitions(y, index),
        "event_cell_transitions": {name: transitions(y[event == name], index[event == name]) for name in sorted(set(event))},
        "external_score_diagnostics": {arm: score_diagnostics(y, score) for arm, score in zip(ARMS, scores, strict=True)},
        "flood_vs_permanent_water_auc_by_event": water_separation_by_event(y, event, scores),
        "post_hoc_counterfactuals": {
            "three_class_matches_binary_macro_recall": {
                "cutoff": float(recall_cutoff), **rates(y, event, scores[1] >= recall_cutoff),
            },
            "three_class_caps_water_flags_at_binary_count": {
                "cutoff": float(fpr_cutoff), **rates(y, event, scores[1] >= fpr_cutoff),
            },
        },
        "receipts": {"prior_prediction_issue_sha256": summary["issue_sha256"], "reference_sha256": summary["labels_sha256"]},
    }
    if not args.scores_only:
        full_probabilities, error, val = probabilities_and_validation(full_scores[1], full_event, ids, cutoffs, issue, data_receipt)
        result["three_class_score_reproduction_max_abs_diff"] = error
        result["class_channel_diagnostics"] = full_class_diagnostics(y, full_probabilities[keep], masks)
        result["validation_score_diagnostics"] = val

    output = HERE / "diagnosis.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
