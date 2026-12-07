"""Score frozen surface-water maps with whole events as the evaluation units."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_LABELS = {
    "otsu": "VH threshold",
    "logistic": "Pixel logistic",
    "spatial_tree": "Spatial boosting",
    "cnn": "CNN",
}
COLORS = {
    "otsu": "#8ba9b8",
    "logistic": "#648595",
    "spatial_tree": "#364b5c",
    "cnn": "#12618f",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def aligned(candidate, expected):
    candidate = np.asarray(candidate).astype(str)
    expected = np.asarray(expected).astype(str)
    found = {identifier: i for i, identifier in enumerate(candidate)}
    if len(found) != len(candidate) or not set(expected) <= set(found):
        raise ValueError("Issued prediction IDs do not uniquely cover the test roster.")
    return np.array([found[key] for key in expected])


def statistics(truth, mask):
    if truth.shape != mask.shape or not np.isin(mask, (False, True)).all():
        raise ValueError("Masks must have the test labels' shape and contain only 0 or 1.")
    positive = truth == 1
    negative = truth == 0
    tp = int(np.count_nonzero(positive & mask))
    fp = int(np.count_nonzero(negative & mask))
    fn = int(np.count_nonzero(positive & ~mask))
    tn = int(np.count_nonzero(negative & ~mask))
    return {
        "valid_pixels": tp + fp + fn + tn, "reference_water_pixels": tp + fn,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def test_roster(path, label_path, protocol):
    with np.load(path, allow_pickle=False) as dataset:
        split = dataset["split"].astype(str)
        if "val" in split:
            split = np.where(split == "val", "validation", split)
        event = dataset["event"].astype(str)
        tile_id = dataset["tile_id"].astype(str)
        if len(np.unique(tile_id)) != len(tile_id) or set(np.unique(split)) != set(protocol["event_splits"]):
            raise ValueError("Invalid tile IDs or unexpected split names.")
        for name, expected in protocol["event_splits"].items():
            use = split == name
            if set(event[use]) != set(expected) or int(use.sum()) != protocol["tile_counts_expected"][name]:
                raise ValueError(f"Dataset differs from the frozen {name} event split.")
        test = split == "test"
        expected = tile_id[test]
        if "y" in dataset and np.any(dataset["y"][test] != -1):
            raise ValueError("Test labels were present in the model input package.")
        with np.load(label_path, allow_pickle=False) as labels:
            ix = aligned(labels["tile_id"], expected)
            if len(ix) != len(labels["tile_id"]):
                raise ValueError("Withheld hand labels differ from the test roster.")
            y = labels["y"][ix]
        if y.shape != (len(expected), 128, 128) or not np.isin(y, (-1, 0, 1)).all():
            raise ValueError("Unexpected hand-label shape or value.")
        return expected, event[test], y, dataset["x"][test]


def render(rows, all_scores, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = sorted({x["event"] for x in rows if x["event"] != "Pooled"})
    x = np.arange(len(labels) + 1)
    fig, ax = plt.subplots(figsize=(10.6, 5.2), dpi=170)
    fig.subplots_adjust(left=.09, right=.98, top=.81, bottom=.19)
    fig.text(.09, .94, "How well did the models map water on new events?", fontsize=20, weight="bold", color="#17242c")
    fig.text(.09, .874, "Water intersection over union (IoU). Higher means a closer match to the hand labels.", fontsize=10.5, color="#4c5b67")
    width = .19
    for j, (model, label) in enumerate(MODEL_LABELS.items()):
        lookup = {x["event"]: x["iou"] for x in rows if x["model"] == model}
        values = [lookup[k] for k in labels] + [all_scores[model]["equal_event_iou"]]
        plot = ax.bar(x + (j - 1.5) * width, np.array(values, dtype=float) * 100, width=.173, color=COLORS[model], label=label)
        if values[-1] is not None:
            ax.bar_label(plot, labels=[""] * len(labels) + [f"{values[-1] * 100:.1f}%"], padding=3, fontsize=8)
    counts = {name: next(r["tiles"] for r in rows if r["event"]==name) for name in labels}
    ax.set_xticks(x, [f"{name}\n{counts[name]} tiles" for name in labels] + ["Equal-event mean"])
    ax.set_ylabel("Water IoU (%)")
    ax.set_ylim(0, 107)
    ax.axvline(len(labels)-.5, color="#d5e1e7", lw=1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5ebef")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#a9b8bf")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.145), frameon=False, ncol=4, fontsize=9)
    fig.savefig(out / "water_iou_by_event.png", facecolor="white")
    plt.close(fig)


def render_example(x, y, masks, ids, events, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    order = []
    for event in np.unique(events):
        eligible = np.where((events == event) & np.any(y == 1, axis=(1, 2)))[0]
        if len(eligible):
            areas = np.count_nonzero(y[eligible] == 1, axis=(1, 2)) / np.maximum(1, np.count_nonzero(y[eligible] >= 0, axis=(1, 2)))
            order.append(eligible[np.lexsort((ids[eligible], areas))[len(eligible) // 2]])
    if not order:
        return []
    fig, axes = plt.subplots(len(order), 5, figsize=(11.2, 2.6 * len(order)), dpi=165, squeeze=False)
    fig.subplots_adjust(left=.14, right=.985, top=.86, bottom=.055, hspace=.12, wspace=.04)
    fig.text(.14, .96, "What the radar models mapped", fontsize=19, weight="bold", color="#17242c")
    fig.text(.14, .909, "One tile per event at the median labeled water share among water-containing tiles.", fontsize=9.5, color="#4c5b67")
    cmap = ListedColormap(["#818a8f", "#eef1e9", "#12618f"])
    display_models = ["logistic", "spatial_tree", "cnn"]
    titles = ("Radar VH", "Hand label", *(MODEL_LABELS[m] for m in display_models))
    for row, i in enumerate(order):
        for col, ax in enumerate(axes[row]):
            if col == 0:
                ax.imshow(x[i,1], cmap="gray", vmin=-30, vmax=-6, interpolation="none")
                ax.text(-.08,.5,events[i], transform=ax.transAxes, ha="right", va="center", fontsize=10, color="#17242c")
            else:
                layer = y[i] if col == 1 else np.where(y[i] >= 0, masks[display_models[col - 2]][i], -1)
                ax.imshow(layer + 1, cmap=cmap, vmin=0, vmax=2, interpolation="none")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if row == 0:
                ax.set_title(titles[col], fontsize=11, color="#17242c")
    fig.text(.5, .025, "Blue = mapped water    ·    Off-white = mapped land    ·    Gray = outside the reference mask", ha="center", fontsize=8.5, color="#4c5b67")
    fig.savefig(out / "held_out_map_examples.png", facecolor="white")
    plt.close(fig)
    return [str(ids[i]) for i in order]


def verify_frozen_inputs(dataset_path, label_path, baseline_path, cnn_path, cnn_receipt):
    data_hash = sha(dataset_path)
    data_receipt = json.loads((dataset_path.parent / "receipt.json").read_text())
    if data_receipt["files"][dataset_path.name] != data_hash or data_receipt["files"][label_path.name] != sha(label_path):
        raise ValueError("Dataset or held-out labels differ from the acquisition receipt.")
    issue = json.loads((baseline_path.parent / "issue.json").read_text())
    freeze_path = baseline_path.parent / "freeze.json"
    conventional = json.loads(freeze_path.read_text())
    if (
        issue["predictions_sha256"] != sha(baseline_path)
        or issue["freeze_sha256"] != sha(freeze_path)
        or conventional["data_sha256"] != data_hash
        or conventional["test_labels_used"] is not False
        or issue["test_labels_opened"] is not False
        or conventional["models_sha256"] != sha(baseline_path.parent / "models.joblib")
    ):
        raise ValueError("Conventional forecasts fail the frozen-artifact check.")
    neural = json.loads(cnn_receipt.read_text())
    freeze_path = cnn_path.parent / "freeze.json"
    freeze = json.loads(freeze_path.read_text())
    if (
        neural["predictions_sha256"] != sha(cnn_path)
        or neural["freeze_sha256"] != sha(freeze_path)
        or neural["data_sha256"] != data_hash
        or neural["test_labels_read"] is not False
        or freeze["validation_only_selection"] is not True
        or freeze["checkpoint_sha256"] != sha(cnn_path.parent / "checkpoint.pt")
    ):
        raise ValueError("CNN forecasts fail the frozen-artifact check.")
    return float(freeze["threshold"])


def score(dataset_path, label_path, baseline_path, cnn_path, threshold, out):
    protocol_path = HERE / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    tile_id, event, y, x = test_roster(dataset_path, label_path, protocol)
    with np.load(baseline_path, allow_pickle=False) as baseline:
        ix = aligned(baseline["tile_id"], tile_id)
        if len(ix) != len(baseline["tile_id"]) or not np.array_equal(baseline["event"][ix].astype(str), event):
            raise ValueError("Conventional predictions are not the frozen test roster.")
        masks = {k: baseline[k][ix] for k in ("otsu", "logistic", "spatial_tree")}
    with np.load(cnn_path, allow_pickle=False) as neural:
        jx = aligned(neural["tile_id"], tile_id)
        if not np.array_equal(neural["event"][jx].astype(str), event) or not np.all(neural["split"][jx].astype(str) == "test"):
            raise ValueError("CNN predictions are not the frozen test roster.")
        p = neural["water_probability"][jx]
        if not np.isfinite(p).all() or (p.min() < 0 or p.max() > 1):
            raise ValueError("Invalid probabilities.")
        masks["cnn"] = p >= threshold
        if "mask" in neural and not np.array_equal(masks["cnn"], neural["mask"][jx]):
            raise ValueError("Stored neural masks disagree with the frozen threshold.")
    rows, all_scores = [], {}
    for k, mask in masks.items():
        if not np.isin(mask, (0, 1)).all():
            raise ValueError(f"{k} has non-binary predictions.")
        mask = mask.astype(bool)
        group = []
        for group_event in np.unique(event):
            choose = group_event == event
            result = statistics(y[choose], mask[choose])
            rows.append({"model": k, "event": group_event, "tiles": int(choose.sum()), **result})
            if result["iou"] is not None:
                group.append(result["iou"])
        result = statistics(y, mask)
        rows.append({"model": k, "event": "Pooled", "tiles": len(y), **result})
        all_scores[k] = {"equal_event_iou": float(np.mean(group)), "scoreable_events": len(group), **result}
    strongest_baseline = max((m for m in masks if m != "cnn"), key=lambda m: all_scores[m]["equal_event_iou"])
    summary = {
        "protocol_sha256": sha(protocol_path), "dataset_sha256": sha(dataset_path),
        "withheld_label_sha256": sha(label_path),
        "issued_baselines_sha256": sha(baseline_path), "issued_neural_sha256": sha(cnn_path),
        "test_tiles": len(y), "test_events": sorted(set(event)), "cnn_threshold": threshold,
        "scores": all_scores, "strongest_baseline": strongest_baseline,
        "cnn_minus_strongest_baseline_iou": all_scores["cnn"]["equal_event_iou"] - all_scores[strongest_baseline]["equal_event_iou"],
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "test_scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    render(rows, all_scores, out)
    summary["map_example_ids"] = render_example(x, y, masks, tile_id, event, out)
    (out / "test_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary["scores"], indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HERE / "data" / "tiles.npz")
    parser.add_argument("--labels", type=Path, default=HERE / "data" / "test_labels.npz")
    parser.add_argument("--baseline-predictions", type=Path, default=HERE / "baselines" / "test_predictions.npz")
    parser.add_argument("--cnn-predictions", type=Path, default=HERE / "cnn" / "predictions.npz")
    parser.add_argument("--cnn-receipt", type=Path, default=HERE / "cnn" / "receipt.json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    threshold = verify_frozen_inputs(
        args.dataset, args.labels, args.baseline_predictions, args.cnn_predictions, args.cnn_receipt
    )
    if not 0 < threshold < 1:
        raise ValueError("Expected a frozen validation-selected CNN threshold.")
    score(args.dataset, args.labels, args.baseline_predictions, args.cnn_predictions, threshold, args.output)
