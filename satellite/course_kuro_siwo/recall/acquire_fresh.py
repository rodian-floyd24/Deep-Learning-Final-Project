"""Freeze and acquire a fresh Kuro Siwo activation sample for recall evaluation."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ORIGINAL = ROOT / "data"
DATA = HERE / "data"
sys.path.insert(0, str(ROOT))
import acquire as source

LIMIT = 16
PROBE_SIZE = 2_650_240


def eligibility(meta):
    return (
        meta["before_date"] is not None
        and meta["before_date"] < meta["event_date"] <= meta["after_date"]
    )


def stable(tile_id):
    return hashlib.sha256(f"kuro-recall-v1|{tile_id}".encode()).hexdigest()


def load_inputs():
    inventory = json.loads((ORIGINAL / "activation_inventory.json").read_text())
    plan = json.loads((ORIGINAL / "sample_plan.json").read_text())
    receipt = json.loads((ORIGINAL / "receipt.json").read_text())
    used_acts = {tile["event"] for tile in receipt["tiles"]}
    used_acts |= {event for ids in plan["events"].values() for event in ids}
    used_ids = {tile["grid_id"] for tile in receipt["tiles"]}
    all_acts = {event for ids in inventory["official_actids"].values() for event in ids}
    return inventory, used_acts, used_ids, all_acts


def extra_probes(inventory, targets):
    """Search the narrow gaps around known activation IDs in sorted archive ranges."""
    ranges_and_anchors = {}
    for group in ("test", "train"):
        shards = [s for s in inventory["shards"] if s["official_split"] == group]
        base = {}
        cursor = 0
        for shard in shards:
            base[shard["path"]] = cursor
            cursor += shard["size"]
        anchors = sorted(
            (base[w["shard"]] + tile["start"], int(tile["event"]))
            for w in inventory["windows"] if w["shard"] in base
            for tile in w["tiles"]
        )
        if any(left[1] > right[1] for left, right in zip(anchors, anchors[1:])):
            raise ValueError("Unexpected activation order in the pinned archive.")
        ranges_and_anchors[group] = (shards, [base[s["path"]] for s in shards], anchors)

    def locate(value):
        event = int(value)
        probes = []
        for shards, starts, anchors in ranges_and_anchors.values():
            lows = [position for position, activation in anchors if activation < event]
            highs = [position for position, activation in anchors if activation > event]
            if not lows or not highs:
                continue
            lo, hi = max(lows), min(highs)
            for _ in range(10):
                if hi - lo < 2_000_000:
                    break
                mid = (lo + hi) // 2
                idx = bisect_right(starts, mid) - 1
                shard = shards[idx]
                origin = starts[idx]
                begin = max(0, min(mid - origin - 450_000, shard["size"] - PROBE_SIZE))
                begin = begin // source.HEADER * source.HEADER
                tiles = source.records_in(source.get_range(shard, begin, PROBE_SIZE), begin)
                probes.append({"shard": shard["path"], "offset": begin, "tiles": tiles})
                if any(t["event"] == value and eligibility(t) for t in tiles):
                    print(f"Located activation {value} after {len(probes)} metadata probes.", flush=True)
                    return probes
                lo_next = max([lo] + [origin+t["start"] for t in tiles if int(t["event"]) < event])
                hi_next = min([hi] + [origin+t["start"] for t in tiles if int(t["event"]) > event])
                if (lo_next, hi_next) == (lo, hi):
                    break
                lo, hi = lo_next, hi_next
        print(f"No dated pair found for activation {value} in {len(probes)} bounded metadata probes.", flush=True)
        return probes

    with ThreadPoolExecutor(max_workers=5) as pool:
        return [probe for probes in pool.map(locate, targets) for probe in probes]


def freeze_plan():
    inv, used_acts, used_ids, all_acts = load_inputs()
    candidates = all_acts - used_acts
    already = {
        tile["event"] for window in inv["windows"] for tile in window["tiles"]
        if eligibility(tile) and tile["grid_id"] not in used_ids
    }
    probes_path = DATA / "extra_probes.json"
    if probes_path.exists():
        probes = json.loads(probes_path.read_text())
    else:
        probes = extra_probes(inv, sorted(candidates-already, key=int))
        source.write_json(probes_path, probes)
    inv["windows"].extend(probes)
    points = defaultdict(set)
    for window in inv["windows"]:
        for tile in window["tiles"]:
            if eligibility(tile) and tile["event"] in candidates and tile["grid_id"] not in used_ids:
                points[tile["event"]].add((window["shard"], tile["start"]))
    if not points:
        raise ValueError("The pinned release yielded no unused activations.")
    catalogue = (ORIGINAL / "catalogue.yaml").read_text()
    regions = dict(re.findall(r"act_id: (\d+)\n\s+act_region: ([^\n]+)", catalogue))
    shards = {s["path"]: s for s in inv["shards"]}
    requests = {}
    for event in sorted(points, key=int):
        anchors = sorted(points[event])
        # Two separated byte windows provide at least 16 candidate positions
        # without downloading whole archives. Adjacent anchors use one window.
        first, last = anchors[0], anchors[-1]
        separate = first[0] != last[0] or last[1]-first[1] > 24*source.SAMPLE
        chosen = (first, last) if separate else (anchors[len(anchors)//2],)
        length = (LIMIT // len(chosen) + 5) * source.SAMPLE
        for path, start in chosen:
            offset = max(0, min(start - length//3, shards[path]["size"]-length))
            offset = offset // source.HEADER * source.HEADER
            requests[(path, offset, length)] = {"shard": path, "offset": offset, "length": length}
    plan = {
        "created_utc": source.now(), "source": source.BASE, "revision": source.VERSION,
        "original_receipt_sha256": source.file_hash(ORIGINAL/"receipt.json"),
        "inventory_sha256": source.file_hash(ORIGINAL/"activation_inventory.json"),
        "extra_probes_sha256": source.file_hash(probes_path),
        "selection_rule": "Exclude every original activation and grid ID. Locate published unused activations using dates and metadata-only archive probes. Choose one or two separated fixed windows for each. Select at most 16 dated tiles per activation by an independent SHA-256 ordering of tile UUIDs, without looking at label proportions. Every arm uses the same cohort.",
        "fresh_activations": {event: regions[event].strip() for event in sorted(points, key=int)},
        "original_activations_excluded": sorted(used_acts, key=int),
        "official_activations_without_paired_anchor": sorted(candidates-set(points), key=int),
        "max_tiles_per_activation": LIMIT,
        "range_requests": list(requests.values()),
    }
    source.write_json(DATA/"plan.json", plan)
    print(f"Frozen {len(points)} unused activations before decoding labels. {len(requests)} range requests, "
          f"{sum(row['length'] for row in plan['range_requests'])/1e6:.0f} MB.", flush=True)


def pack(workers):
    plan = json.loads((DATA/"plan.json").read_text())
    inv, used_acts, used_ids, _ = load_inputs()
    if source.file_hash(ORIGINAL/"receipt.json") != plan["original_receipt_sha256"]:
        raise ValueError("Original study receipt no longer matches the fresh-cohort freeze.")
    source.DATA = DATA
    eligible_acts = set(plan["fresh_activations"])
    if eligible_acts & used_acts:
        raise ValueError("A prior activation appeared in the fresh plan.")
    shards = {row["path"]: row for row in inv["shards"]}
    requests = [(shards[row["shard"]], row["offset"], row["length"]) for row in plan["range_requests"]]
    candidates = defaultdict(dict)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, rows in enumerate(pool.map(source.window_for, requests), 1):
            for meta, contents, shard in rows:
                event, tile_id = meta["event"], meta["grid_id"]
                if event in eligible_acts and tile_id not in used_ids and eligibility(meta):
                    candidates[event].setdefault(tile_id, (meta, contents, shard))
            if i % 5 == 0 or i == len(requests):
                print(f"Read {i}/{len(requests)} fresh ranges.", flush=True)
    selected = [
        (event, tile_id, candidates[event][tile_id])
        for event in sorted(candidates, key=int)
        for tile_id in sorted(candidates[event], key=stable)[:plan["max_tiles_per_activation"]]
    ]
    if not selected:
        raise ValueError("Bounded fresh ranges contained no eligible radar tiles.")
    grid = [tile_id for _, tile_id, _ in selected]
    if len(grid) != len(set(grid)) or set(grid) & used_ids:
        raise ValueError("New cohort could not verify globally unique fresh tile IDs.")
    # The roster is determined in full before reading any annotation values.
    roster = [
        {"event": event, "tile_id": tile_id, "shard": shard, **meta}
        for event, tile_id, (meta, _, shard) in selected
    ]
    source.write_json(DATA/"roster.json", {
        "created_utc": source.now(), "plan_sha256": source.file_hash(DATA/"plan.json"),
        "candidate_counts": {event: len(rows) for event, rows in candidates.items()},
        "tiles": roster,
    })
    x, y = [], []
    for event, tile_id, (meta, contents, shard) in selected:
        before = meta["before_product"]
        power = np.stack([
            source.as_array(contents[key])
            for key in (before+"_vv.npy", before+"_vh.npy", "flood_vv.npy", "flood_vh.npy")
        ])
        frame, support = source.pool_radar(power)
        label = source.pool_label(source.as_array(contents["mask.npy"]), source.as_array(contents["valid_mask.npy"]), support)
        x.append(frame)
        y.append(label)
    groups = np.asarray([event for event, _, _ in selected])
    ids = np.asarray(grid)
    source.write_npz(DATA/"fresh_tiles.npz", x=np.stack(x), tile_id=ids, event=groups)
    source.write_npz(DATA/"fresh_labels.npz", y=np.stack(y), tile_id=ids)
    receipt = {
        "created_utc": source.now(), "source": source.BASE, "revision": source.VERSION,
        "files": {name: source.file_hash(DATA/name) for name in ("fresh_tiles.npz","fresh_labels.npz","plan.json","roster.json")},
        "layout": {"shape": [len(x), 4, 112, 112], "band_order": ["before_vv","before_vh","after_vv","after_vh"],
                   "units": "dB from the original 2x2 aligned pooling operator",
                   "labels": {"ignore": -1, "land": 0, "permanent_water": 1, "flood": 2}},
        "event_counts": dict(Counter(groups.tolist())),
        "regions": {event: plan["fresh_activations"][event] for event in sorted(set(groups),key=int)},
        "planned_events_without_complete_tiles": sorted(eligible_acts-set(groups), key=int),
        "original_activation_overlap": [], "original_grid_overlap": [],
    }
    source.write_json(DATA/"receipt.json", receipt)
    print(f"Fresh data committed: {len(x)} paired tiles in {len(set(groups))} unused floods.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan","sample"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    if args.action == "plan":
        if (DATA/"plan.json").exists():
            raise ValueError("Sample plan already frozen.")
        freeze_plan()
    else:
        pack(args.workers)
