"""Reproduce the activation 562 diagnostic without fitting or issuing any model."""
import csv
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
EVENT = "562"
MODES = ("post", "paired")
TRANSITIONS = ((False, False), (False, True), (True, False), (True, True))


def read(relative):
    return json.loads((ROOT / relative).read_text())


def digest(relative):
    with (ROOT / relative).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lookup(ids, target):
    index = {str(item): j for j, item in enumerate(ids)}
    assert len(index) == len(ids)
    return [index[str(item)] for item in target]


def ratio(n, d):
    return n / d if d else None


def spatial_counts(reference, mask):
    flood = reference == 2
    permanent = reference == 1
    land = reference == 0
    return {
        "tp": int(np.count_nonzero(flood & mask)),
        "fn": int(np.count_nonzero(flood & ~mask)),
        "fp_land": int(np.count_nonzero(land & mask)),
        "fp_permanent": int(np.count_nonzero(permanent & mask)),
    }


def render(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    informative = [row for row in rows if row["flood_pixels"]]
    informative.sort(key=lambda row: (-row["flood_pixels"], row["source_tile"]))
    positions = np.arange(len(informative))
    fig, ax = plt.subplots(figsize=(8.7, 5.5), dpi=160)
    fig.subplots_adjust(left=.22, right=.94, top=.79, bottom=.16)
    fig.text(.065, .94, "Burketown lost flood recall across the sampled footprint", fontsize=16, weight="bold", color="#182730")
    fig.text(.065, .873, "Spatial boosting on the same labeled pixels. All tiles use the same before and after dates.", fontsize=9.5, color="#4a5c67")
    ax.barh(positions+.18, [row["post_recall"] for row in informative], .34, color="#a3b8c5", label="Post only")
    ax.barh(positions-.18, [row["paired_recall"] for row in informative], .34, color="#146086", label="Before and after")
    ax.set_yticks(positions, [f"{row['source_tile']}  ·  {row['flood_pixels']:,}" for row in informative])
    ax.set_xlim(0, 1)
    ax.set_ylim(-.55, len(positions)-.45)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Flood recall (share of reference flood pixels detected)")
    fig.text(.065,.825,"Archive tile ID  ·  Reference flood pixels", fontsize=9, color="#4a5c67")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e4ebef")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.legend(ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(.60,.011))
    fig.savefig(OUT / "burketown_tile_recall.png", facecolor="white")
    plt.close(fig)


def main():
    receipt = read("data/receipt.json")
    tiles = [row for row in receipt["tiles"] if row["event"] == EVENT]
    assert len(tiles) == 14 and all(row["split"] == "test" for row in tiles)
    tiles.sort(key=lambda item: item["prefix"])
    ids = [row["grid_id"] for row in tiles]
    issued = read("issued_models.json")
    with np.load(ROOT/"data/test_labels.npz", allow_pickle=False) as data:
        y = data["y"][lookup(data["tile_id"], ids)]
    with np.load(ROOT/"data/tiles.npz", allow_pickle=False) as data:
        index = lookup(data["tile_id"], ids)
        assert (data["y"][index] == -1).all()
        assert np.all(data["event"][index] == EVENT)
        x = data["x"][index]
    assert np.isin(y, [-1, 0, 1, 2]).all()
    assert np.isfinite(x.transpose(0,2,3,1)[y >= 0]).all()

    scores = {}
    masks = {}
    totals = {}
    for mode in MODES:
        info = issued[f"spatial_{mode}"]
        for name, expected in info["sha256"].items():
            assert digest(info[name]) == expected
        with np.load(ROOT / info["predictions"], allow_pickle=False) as data:
            index = lookup(data["tile_id"], ids)
            assert np.all(data["event"][index] == EVENT)
            scores[mode] = data[info["score_key"]][index]
            mask = data[info["mask_key"]][index]
            assert np.array_equal(scores[mode] >= info["threshold"], mask)
            masks[mode] = mask.astype(bool)
        counts = spatial_counts(y, masks[mode])
        tp, fn, fp = counts["tp"], counts["fn"], counts["fp_land"] + counts["fp_permanent"]
        totals[mode] = dict(
            **counts, threshold=info["threshold"], recall=ratio(tp,tp+fn),
            iou=ratio(tp,tp+fn+fp), precision=ratio(tp,tp+fp),
            permanent_water_fpr=ratio(counts["fp_permanent"],int(np.count_nonzero(y==1))),
            land_fpr=ratio(counts["fp_land"],int(np.count_nonzero(y==0))),
        )

    source_scores = {
        row["model"]: row
        for row in csv.DictReader((ROOT/"results/test_scores.csv").open())
        if row["event"] == EVENT
    }
    for mode in MODES:
        row = source_scores[f"spatial_{mode}"]
        for key in ("tp", "fn", "fp_land", "fp_permanent"):
            assert int(row[key]) == totals[mode][key]
        for key in ("recall","iou","precision"):
            assert np.isclose(float(row[f"flood_{key}"]), totals[mode][key])

    rows = []
    for j, tile in enumerate(tiles):
        tile_y = y[j]
        n_flood = int(np.count_nonzero(tile_y == 2))
        data = {
            "source_tile": tile["prefix"], "tile_id": tile["grid_id"],
            "before_date": tile["before_date"], "after_date": tile["after_date"],
            "valid_pixels": int(np.count_nonzero(tile_y >= 0)),
            "flood_pixels": n_flood,
            "land_pixels": int(np.count_nonzero(tile_y == 0)),
            "permanent_water_pixels": int(np.count_nonzero(tile_y == 1)),
        }
        for mode in MODES:
            counts = spatial_counts(tile_y, masks[mode][j])
            data.update({f"{mode}_{key}": value for key, value in counts.items()})
            data[f"{mode}_recall"] = ratio(counts["tp"],n_flood)
        data["net_flood_tp_lost"] = data["post_tp"] - data["paired_tp"]
        rows.append(data)

    result = {}
    for cls, name in ((0,"land"),(1,"permanent_water"),(2,"flood")):
        subset = y==cls
        result[name] = {
            f"{int(a)}_to_{int(b)}": int(np.count_nonzero(subset & (masks["post"]==a) & (masks["paired"]==b)))
            for a,b in TRANSITIONS
        }
    flood_confidence = {}
    for a,b in TRANSITIONS:
        subset = (y==2) & (masks["post"]==a) & (masks["paired"]==b)
        if subset.any():
            change = x[:,2:] - x[:,:2]
            flood_confidence[f"{int(a)}_to_{int(b)}"] = {
                "pixels": int(subset.sum()),
                "median_post_model_score": float(np.median(scores["post"][subset])),
                "median_paired_model_score": float(np.median(scores["paired"][subset])),
                "median_vv_change_db": float(np.median(change[:,0][subset])),
                "median_vh_change_db": float(np.median(change[:,1][subset])),
            }
    d = {
        "activation": EVENT, "location": "Burketown, Australia", "tile_count": len(tiles),
        "tile_classes": {
            "land": int(np.count_nonzero(y==0)), "permanent_water": int(np.count_nonzero(y==1)),
            "flood": int(np.count_nonzero(y==2)), "ignored": int(np.count_nonzero(y<0)),
        },
        "scene_dates": {
            "before": sorted({row["before_date"] for row in tiles}),
            "after": sorted({row["after_date"] for row in tiles}),
            "event": sorted({row["event_date"] for row in tiles}),
            "gap_days": sorted({(date.fromisoformat(row["after_date"])-date.fromisoformat(row["before_date"])).days for row in tiles}),
        },
        "counts": totals, "mask_transitions_by_reference_class": result,
        "flood_group_score_and_backscatter": flood_confidence,
        "evidence_sha256": {
            name: digest(name)
            for name in ("data/test_labels.npz", "data/tiles.npz", "data/receipt.json", "baselines/test_predictions.npz", "results/test_scores.csv")
        },
    }
    with (OUT / "tile_counts.csv").open("w", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "diagnostic.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    render(rows)


if __name__ == "__main__":
    main()
