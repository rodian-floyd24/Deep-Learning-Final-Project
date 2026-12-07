"""Compare frozen before-and-after model predictions on held-out flood events."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parent
ARMS = ("logistic_post", "logistic_paired", "spatial_post", "spatial_paired", "cnn_post", "cnn_paired")
LABELS = {"logistic": "Logistic regression", "spatial": "Spatial boosting", "cnn": "Compact CNN"}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def jread(path):
    return json.loads(Path(path).read_text())



def event_titles():
    catalogue = ROOT/"data/catalogue.yaml"
    names = {}
    if catalogue.is_file():
        for match in re.finditer(r"^  - act_id: (\d+)\s*\n    act_region: (.+)", catalogue.read_text(), re.MULTILINE):
            names[match[1]] = match[2].strip().strip("'\"")
    return names


def index_of(available, target):
    lookup = {str(key): i for i, key in enumerate(available)}
    if len(lookup) != len(available) or set(lookup) != set(map(str, target)):
        raise ValueError("Issued tile IDs differ from the frozen holdout roster.")
    return [lookup[str(key)] for key in target]


def frozen_raster(path, ids, events, expected_shape, *, mask_key="mask", score_key="water_probability", threshold=None):
    with np.load(path, allow_pickle=False) as frame:
        ix = index_of(frame["tile_id"], ids)
        if not np.array_equal(frame["event"][ix].astype(str), events):
            raise ValueError(f"Event assignments changed in {path}.")
        mask = frame[mask_key][ix]
        if mask.shape != expected_shape or not np.isin(mask, [0, 1]).all():
            raise ValueError(f"Invalid mask in {path}.")
        if score_key in frame:
            scores = frame[score_key][ix]
            if scores.shape != expected_shape or not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
                raise ValueError(f"Invalid score range in {path}.")
            if threshold is not None and not np.array_equal(scores >= threshold, mask):
                raise ValueError(f"Mask and threshold differ in {path}.")
    return mask.astype(bool)


def ratio(n, d):
    return n / d if d else None


def metrics(y, predicted):
    flood = y == 2
    permanent = y == 1
    land = y == 0
    valid = y >= 0
    tp = int(np.count_nonzero(flood & predicted))
    fn = int(np.count_nonzero(flood & ~predicted))
    fp_permanent = int(np.count_nonzero(permanent & predicted))
    fp_land = int(np.count_nonzero(land & predicted))
    permanent_count = int(permanent.sum())
    fp = fp_permanent + fp_land
    return dict(
        labeled_pixels=int(valid.sum()), flood_pixels=tp+fn, permanent_water_pixels=permanent_count,
        tp=tp, fn=fn, fp_land=fp_land, fp_permanent=fp_permanent,
        flood_iou=ratio(tp, tp+fn+fp), flood_precision=ratio(tp, tp+fp), flood_recall=ratio(tp, tp+fn),
        permanent_water_fpr=ratio(fp_permanent, permanent_count),
        permanent_water_share_of_false_alarms=ratio(fp_permanent, fp),
    )


def chart(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.35), dpi=160)
    fig.subplots_adjust(left=.075, right=.98, top=.78, bottom=.22, wspace=.22)
    fig.text(.075, .934, "Did the before image help map new flooding?", fontsize=20, weight="bold", color="#17242c")
    events = len(summary["test_events"])
    fig.text(.075, .87, f"Kuro Siwo  ·  {events} held-out flood events  ·  {summary['test_tiles']:,} matched radar tiles", fontsize=11, color="#4c5b67")
    axes[0].set_title("New-flood overlap", loc="left", weight="bold")
    axes[1].set_title("Permanent water labeled as flood", loc="left", weight="bold")
    for ax, key in zip(axes, ("mean_event_flood_iou", "pooled_permanent_water_fpr")):
        centers = np.arange(len(models))
        for offset, mode, label, color in ((-.18, "post", "After only", "#9db4c0"), (.18, "paired", "Before and after", "#12618f")):
            values = [summary["results"][f"{m}_{mode}"][key] for m in models]
            height = [0 if v is None else v*100 for v in values]
            bars = ax.bar(centers+offset, height, width=.31, color=color, label=label)
            ax.bar_label(bars, labels=["—" if v is None else f"{v*100:.1f}%" for v in values], padding=4, fontsize=9)
        ax.set_xticks(centers, [LABELS[m].replace(" ", "\n", 1) for m in models])
        ax.set_ylabel("Percent")
        ax.set_ylim(0, max(5, ax.get_ylim()[1]*1.13))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e9ee")
        ax.spines[["top", "right", "left"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(.52,.105), ncol=2)
    fig.savefig(output / "radar_comparison.png", facecolor="white")
    plt.close(fig)


def verify_archive(path):
    with np.load(path, allow_pickle=False) as d:
        events = d["event"].astype(str)
        ids = d["tile_id"].astype(str)
        split = d["split"].astype(str)
        split = np.where(split == "val", "validation", split)
        if len(ids) != len(set(ids)) or set(split) != {"train", "validation", "test"}:
            raise ValueError("Invalid split or duplicate input tiles.")
        for event in np.unique(events):
            if len(set(split[events == event])) != 1:
                raise ValueError("An event appears in multiple splits.")
        use = split == "test"
        if "y" in d and np.any(d["y"][use] != -1):
            raise ValueError("Test labels were present in the fit archive.")
    return ids[use], events[use], {name: int((split == name).sum()) for name in np.unique(split)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=Path, default=ROOT/"data/tiles.npz")
    parser.add_argument("--labels", type=Path, default=ROOT/"data/test_labels.npz")
    parser.add_argument("--output", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    ids, events, split_counts = verify_archive(args.tiles)

    data_receipt = jread(args.tiles.parent/"receipt.json")
    if any(data_receipt["files"][path.name] != digest(path) for path in (args.tiles,args.labels)):
        raise ValueError("The model inputs or the withheld labels differ from the acquisition receipt.")
    names = event_titles()
    # Load and verify manifests before unsealing the withheld targets.
    artifacts = jread(ROOT/"issued_models.json")
    if set(artifacts) != set(ARMS):
        raise ValueError("The manifest must contain all six frozen arms.")
    digests = {}
    for arm, item in artifacts.items():
        for key in ("predictions", "freeze", *item.get("additional_files", [])):
            file = ROOT/item[key]
            actual = digest(file)
            if item["sha256"][key] != actual:
                raise ValueError(f"{arm} {key} differs from the freeze.")
            digests[str(file.relative_to(ROOT))] = actual
    with np.load(args.labels, allow_pickle=False) as holdout:
        order = index_of(holdout["tile_id"], ids)
        y = holdout["y"][order]
    if y.ndim != 3 or len(y) != len(ids) or not np.isin(y, [-1,0,1,2]).all():
        raise ValueError("Unexpected holdout label values or dimensions.")

    rows, results = [], {}
    for arm in ARMS:
        item = artifacts[arm]
        mask = frozen_raster(ROOT/item["predictions"], ids, events, y.shape,
                             mask_key=item["mask_key"], score_key=item["score_key"], threshold=item["threshold"])
        per_event = []
        for event in np.unique(events):
            sub = events == event
            row = {"model":arm, "event":event, "event_name":names.get(event,event), "tiles":int(sub.sum()), **metrics(y[sub],mask[sub])}
            rows.append(row)
            per_event.append(row)
        pooled = metrics(y,mask)
        rows.append({"model":arm, "event":"Pooled", "event_name":"All", "tiles":len(y), **pooled})
        iou = [r["flood_iou"] for r in per_event if r["flood_pixels"] > 0]
        permanent = [r["permanent_water_fpr"] for r in per_event if r["permanent_water_fpr"] is not None]
        results[arm] = {
            "threshold":item["threshold"], "validation_flood_iou":item["validation_flood_iou"],
            "mean_event_flood_iou":float(np.mean(iou)) if iou else None,
            "events_with_flood_union":len(iou), "events_with_permanent_water":len(permanent),
            "mean_event_permanent_water_fpr":float(np.mean(permanent)) if permanent else None,
            **{f"pooled_{k}":v for k,v in pooled.items()},
        }
    winner = max(ARMS, key=lambda a: (
        results[a]["mean_event_flood_iou"] if results[a]["mean_event_flood_iou"] is not None else -1,
        -results[a]["pooled_permanent_water_fpr"] if results[a]["pooled_permanent_water_fpr"] is not None else -1,
    ))
    validation_choice = max(ARMS, key=lambda a: results[a]["validation_flood_iou"])
    deltas = {m:results[f"{m}_paired"]["mean_event_flood_iou"]-results[f"{m}_post"]["mean_event_flood_iou"] for m in LABELS}
    summary = {
        "protocol_sha256":digest(ROOT/"protocol.json"), "tile_sha256":digest(args.tiles),
        "withheld_label_sha256":digest(args.labels), "issued_file_sha256":digests,
        "test_events":sorted(set(events)), "test_event_names":{event:names.get(event,event) for event in sorted(set(events))},
        "test_tiles":len(ids), "split_counts":split_counts,
        "mean_iou_events":[event for event in sorted(set(events)) if np.any(y[events == event] == 2)],
        "results":results, "benchmark_winner":winner, "validation_choice":validation_choice,
        "before_image_iou_change":deltas,
    }
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output/"test_scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output/"before_image_deltas.csv").open("w", newline="") as f:
        records = []
        for model in LABELS:
            by_arm = {arm:{r["event"]:r for r in rows if r["model"]==arm} for arm in (model+"_post",model+"_paired")}
            for event,post in by_arm[model+"_post"].items():
                prepost = by_arm[model+"_paired"][event]
                records.append({
                    "model":model,"event":event,"event_name":post["event_name"],"tiles":post["tiles"],
                    "flood_iou_change":None if None in (prepost["flood_iou"],post["flood_iou"]) else prepost["flood_iou"]-post["flood_iou"],
                    "permanent_water_fpr_change":None if None in (prepost["permanent_water_fpr"],post["permanent_water_fpr"])
                        else prepost["permanent_water_fpr"]-post["permanent_water_fpr"],
                })
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    chart(summary, args.output)
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
