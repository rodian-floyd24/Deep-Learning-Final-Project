"""Calibrate the frozen Kuro Siwo models, issue new masks, and score fresh floods."""
from argparse import ArgumentParser
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ))
from evaluate import ARMS, LABELS, digest, event_titles, index_of, jread, metrics
from freeze_and_save import write_json

DATA = HERE/"data"
OUT = HERE/"results"
ORIGINAL = PROJ/"data/tiles.npz"
PROTOCOL = HERE/"protocol.json"
CUTS = HERE/"validation_freeze.json"
ISSUE = OUT/"fresh_forecasts.npz"
RECEIPT = OUT/"fresh_issue.json"


def now():
    return datetime.now(timezone.utc).isoformat()


def check(ref, expected):
    if digest(ref) != expected:
        raise ValueError(f"Artifact hash differs for {ref}.")


def artifacts():
    known = jread(PROJ/"issued_models.json")
    hashes = {}
    for arm in ARMS:
        spec = known[arm]
        weights = "checkpoint" if arm.startswith("cnn") else "artifact"
        for key in ("freeze", weights):
            path = spec[key]
            expected = spec["sha256"][key]
            check(PROJ/path, expected)
            hashes[path] = expected
    return hashes


def spatial_cube(radar, arm, model, backend):
    # Batch calls to the frozen tree while constructing neighborhood features
    # independently for each tile, as in the original inference path.
    cube = np.full((len(radar), *radar.shape[-2:]), np.nan, dtype=np.float32)
    mode = arm.split("_", 1)[1]
    for start in range(0, len(radar), 12):
        batch = [backend.features(tile, mode, spatial=True) for tile in radar[start:start+12]]
        samples = [fields[valid] for fields, valid in batch]
        if any(len(sample) for sample in samples):
            results = backend.model_scores(model, "spatial", np.concatenate(samples))
            stop = 0
            for i, ((_,valid), rows) in enumerate(zip(batch,samples,strict=True), start):
                cube[i,valid] = results[stop:stop+len(rows)]
                stop += len(rows)
    for i,tile in enumerate(radar[:2]):
        reference,_ = backend.probability_map(tile,arm,model)
        np.testing.assert_array_equal(cube[i],reference)
    return cube


def score_cubes(radar):
    import baselines
    from threadpoolctl import threadpool_limits

    trained = baselines.load_artifact(PROJ/"baselines")
    support = np.isfinite(radar).all(axis=1)
    with threadpool_limits(limits=2):
        for arm in ARMS[:4]:
            model = trained["models"][arm]
            if arm.startswith("spatial"):
                values = spatial_cube(radar, arm, model, baselines)
            else:
                values = np.empty(support.shape, dtype=np.float32)
                for i, tile in enumerate(radar):
                    values[i], _ = baselines.probability_map(tile, arm, model)
            if not np.isfinite(values[support]).all():
                raise ValueError(f"Non-finite {arm} predictions on common support.")
            yield arm, np.where(support, values, np.nan)
    # This Mac can crash if both native inference runtimes load together.
    with TemporaryDirectory() as location:
        temporary = Path(location)
        np.save(temporary/"radar.npy", radar)
        subprocess.run([sys.executable, str(HERE/"cnn_inference.py"), location], check=True)
        for mode in ("post","paired"):
            arm = f"cnn_{mode}"
            values = np.load(temporary/f"{arm}.npy", allow_pickle=False)
            if values.shape != support.shape or not np.isfinite(values[support]).all():
                raise ValueError(f"Invalid {arm} predictions on common support.")
            yield arm, np.where(support, values, np.nan)


def cutoff_for_target(y, event, scores, target):
    if not 0 < target <= 1:
        raise ValueError("Recall target must be in (0, 1].")
    all_scores, all_weights = [], []
    for group in sorted(set(event)):
        labels = y[event == group]
        candidates = scores[event == group][labels == 2]
        if len(candidates):
            if not np.isfinite(candidates).all():
                raise ValueError("Every reference flood cell must have a real prediction.")
            all_scores.append(candidates)
            all_weights.append(np.full(len(candidates), 1.0/len(candidates)))
    if not all_scores:
        raise ValueError("No reference-positive validation event.")
    values = np.concatenate(all_scores)
    weights = np.concatenate(all_weights)/len(all_scores)
    order = np.argsort(-values, kind="stable")
    values = values[order]
    cumulative = np.cumsum(weights[order])
    # Test only the end of each tie group, because equality counts as flood.
    endpoints = np.flatnonzero(np.r_[values[:-1] != values[1:], True])
    qualified = endpoints[cumulative[endpoints] >= target-1e-12]
    return float(values[qualified[0]])


def summarize(y, event, scores, threshold):
    mask = scores >= np.float32(threshold)
    names = event_titles()
    by_event = []
    for group in sorted(set(event)):
        use = event == group
        row = metrics(y[use], mask[use])
        land = int(np.count_nonzero(y[use] == 0))
        by_event.append({
            "event":group, "event_name":names.get(group, group), "tiles":int(use.sum()),
            **row, "land_pixels":land, "land_fpr":row["fp_land"]/land if land else None,
        })
    pooled = metrics(y, mask)
    land = int(np.count_nonzero(y == 0))
    pooled["land_pixels"] = land
    pooled["land_fpr"] = pooled["fp_land"]/land if land else None
    flood_events = [r for r in by_event if r["flood_pixels"] > 0]
    if not flood_events:
        raise ValueError("No scored event has reference flood.")
    return {
        "equal_event_recall":float(np.mean([r["flood_recall"] for r in flood_events])),
        "equal_event_iou":float(np.mean([r["flood_iou"] for r in flood_events])),
        "events_with_flood":len(flood_events),
        "pooled":pooled, "by_event":by_event,
    }


def calibrate():
    hashes = artifacts()
    target = jread(PROTOCOL)["target_recall"]
    with np.load(ORIGINAL, allow_pickle=False) as source:
        use = source["split"].astype(str) == "validation"
        x, y, events = source["x"][use], source["y"][use], source["event"][use].astype(str)
    if np.any((y >= 0) & ~np.isfinite(x).all(axis=1)):
        raise ValueError("Validation labels exceed common radar coverage.")
    cutoffs = {}
    for arm, scores in score_cubes(x):
        threshold = cutoff_for_target(y, events, scores, target)
        terms = summarize(y, events, scores, threshold)
        prior = np.nextafter(np.float32(threshold), np.float32(np.inf))
        higher = summarize(y, events, scores, prior)["equal_event_recall"]
        if terms["equal_event_recall"] < target-1e-12 or higher >= target-1e-12:
            raise ValueError(f"{arm} cutoff did not exactly implement selection.")
        cutoffs[arm] = {"threshold":threshold, **terms}
        print(f"{arm}: cutoff {threshold:.8g}; validation recall {terms['equal_event_recall']:.2%}", flush=True)
    freeze = {
        "frozen_utc":now(), "protocol_sha256":digest(PROTOCOL),
        "original_data_sha256":digest(ORIGINAL), "model_sha256":hashes,
        "validation_tiles":len(x), "validation_events":sorted(set(events)),
        "target_recall":target, "fresh_labels_read":False, "arms":cutoffs,
    }
    write_json(CUTS, freeze)


def validate_freeze():
    freeze = jread(CUTS)
    check(PROTOCOL, freeze["protocol_sha256"])
    check(ORIGINAL, freeze["original_data_sha256"])
    if artifacts() != freeze["model_sha256"] or freeze["fresh_labels_read"] is not False:
        raise ValueError("Model hashes or validation-only cutoff flags changed.")
    return freeze


def save_npz(path, **arrays):
    temp = path.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temp.replace(path)


def issue():
    freeze = validate_freeze()
    path = DATA/"fresh_tiles.npz"
    source_receipt = jread(DATA/"receipt.json")
    check(path, source_receipt["files"][path.name])
    with np.load(path, allow_pickle=False) as source:
        if "y" in source.files:
            raise ValueError("Fresh input archive must exclude reference outcomes.")
        x, ids, events = source["x"], source["tile_id"].astype(str), source["event"].astype(str)
    with np.load(ORIGINAL, allow_pickle=False) as original:
        if set(original["event"].astype(str)) & set(events) or set(original["tile_id"].astype(str)) & set(ids):
            raise ValueError("Fresh evaluation overlaps earlier events or tiles.")
    if len(set(ids)) != len(ids) or len(x) != len(events) or x.shape[1:] != (4,112,112):
        raise ValueError("Invalid fresh data archive.")
    scores = {}
    for arm, prediction in score_cubes(x):
        scores[arm] = prediction
        print(f"{arm}: issued {len(x)} tiles from {len(set(events))} fresh floods", flush=True)
    OUT.mkdir(exist_ok=True)
    save_npz(ISSUE, tile_id=ids, event=events, support=np.isfinite(x).all(axis=1), **scores)
    write_json(RECEIPT, {
        "issued_utc":now(),"validation_freeze_sha256":digest(CUTS),
        "forecast_sha256":digest(ISSUE),"fresh_data_sha256":digest(path),
        "fresh_data_receipt_sha256":digest(DATA/"receipt.json"),
        "test_labels_read":False,"thresholds":{k:v["threshold"] for k,v in freeze["arms"].items()},
        "tiles":len(x),"fresh_events":sorted(set(events)),
    })


def score():
    freeze = validate_freeze()
    receipt = jread(RECEIPT)
    check(ISSUE, receipt["forecast_sha256"])
    check(CUTS, receipt["validation_freeze_sha256"])
    check(DATA/"fresh_tiles.npz", receipt["fresh_data_sha256"])
    check(DATA/"receipt.json", receipt["fresh_data_receipt_sha256"])
    if receipt["test_labels_read"] is not False:
        raise ValueError("Forecast receipt is not independent of labels.")
    labels_path = DATA/"fresh_labels.npz"
    check(labels_path, jread(DATA/"receipt.json")["files"][labels_path.name])
    summary, table = {}, []
    with np.load(ISSUE, allow_pickle=False) as issued, np.load(labels_path, allow_pickle=False) as labels:
        ids, events = issued["tile_id"], issued["event"].astype(str)
        y = labels["y"][index_of(labels["tile_id"], ids)]
        if not np.isin(y,[-1,0,1,2]).all() or np.any((y >= 0) & ~issued["support"]):
            raise ValueError("Reference class or support reconciliation failed.")
        for arm in ARMS:
            cutoff = freeze["arms"][arm]["threshold"]
            if cutoff != receipt["thresholds"][arm]:
                raise ValueError(f"{arm} cutoff changed after predictions.")
            row = summarize(y,events,issued[arm],cutoff)
            summary[arm] = {"threshold":cutoff, **row}
            table.extend({"arm":arm, **r} for r in row["by_event"])
    with (OUT/"test_by_event.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with (OUT/"comparison.csv").open("w",newline="") as f:
        rows=[
            {"arm":arm,"threshold":v["threshold"],"equal_event_recall":v["equal_event_recall"],
             "equal_event_iou":v["equal_event_iou"], **v["pooled"]}
            for arm,v in summary.items()
        ]
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(OUT/"summary.json",{
        "scored_utc":now(),"issue_sha256":digest(RECEIPT),"label_sha256":digest(labels_path),
        "target_recall":freeze["target_recall"],"test_tiles":receipt["tiles"],
        "test_events":receipt["fresh_events"],"results":summary,
    })
    from plot import render
    render(summary, receipt["tiles"], len(receipt["fresh_events"]), freeze["target_recall"], OUT/"comparison.png")
    print(f"Verified six frozen thresholds on {len(receipt['fresh_events'])} fresh floods.")


if __name__=="__main__":
    cmd=ArgumentParser(description=__doc__)
    cmd.add_argument("phase",choices=("calibrate","issue","score"))
    {"calibrate":calibrate,"issue":issue,"score":score}[cmd.parse_args().phase]()
