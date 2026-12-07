"""Freeze and acquire the independent GEOID-Flood v1.1 evaluation cohort."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
from threading import local
import time

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import acquire as kuro

REPO = "https://huggingface.co/datasets/links-ads/geoid-flood"
REVISION = "5952ee373f64fdb2a8f45705d78e78d44a62afcd"
BASE = f"{REPO}/resolve/{REVISION}/"
TREE = "geoid-flood-heldout"
CATALOG = "tile_catalog.parquet"
INDEX = "shard_index.json.gz"
SOURCES_PER_ACTIVATION = 2
CROP_STARTS = (64, 288, 512, 736)
CROP_SIZE = 224
SESSION = local()


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def source_time(product):
    stamp = re.search(r"_(\d{8}T\d{6})_", product)
    if stamp is None:
        raise ValueError(f"No Sentinel-1 acquisition timestamp in {product}")
    return datetime.strptime(stamp.group(1), "%Y%m%dT%H%M%S")


def members():
    catalog_members = defaultdict(dict)
    with gzip.open(HERE / INDEX, "rt") as handle:
        index = json.load(handle)
    for shard in index["shards"]:
        path = shard["path"]
        if not path.startswith(f"{TREE}/shards/test/"):
            continue
        if not ("/s1grd/" in path or "/label/" in path):
            continue
        for name, (offset, n_bytes, digest) in zip(shard["members"], shard["member_index"], strict=True):
            key = re.fullmatch(r"(EMSR\d+-\d+-\d+)_(s1grd_(pre|post)_\d{8}T\d{6}|label)\.tif", Path(name).name)
            if key is None:
                raise ValueError(f"Unexpected publisher member name in {path}: {name}")
            tile, _, role = key.groups()
            role = role or "label"
            if role in catalog_members[tile]:
                raise ValueError(f"Ambiguous {role} for source {tile}.")
            catalog_members[tile][role] = {
                "shard": path, "member": name, "offset": offset, "length": n_bytes, "sha256": digest,
            }
    return catalog_members


def plan():
    import pyarrow.parquet as parquet

    previous = read_json(ROOT / "data/receipt.json")["tiles"] + read_json(ROOT / "recall/data/roster.json")["tiles"]
    previous_events = {f"EMSR{row['event']}" for row in previous}
    previous_last_date = max(row["event_date"][:10] for row in previous)
    existing = HERE / "roster.json"
    if existing.exists():
        raise ValueError("The external roster is already frozen.")
    remote = members()
    columns = ["event_id", "tile_id", "bbox_id", "event_time", "countries", "utm_crs",
               "s1_pre_products", "s1_post_products"]
    rows = parquet.read_table(HERE / CATALOG, columns=columns).to_pylist()
    eligible = defaultdict(list)
    exclusions = Counter()
    events = {row["event_id"] for row in rows}
    if previous_events & events:
        raise ValueError("GEOID-Flood held-out activation overlaps a previously evaluated activation.")
    for row in rows:
        event = row["event_id"]
        stamp = datetime.fromisoformat(row["event_time"])
        if stamp.date().isoformat() <= previous_last_date:
            raise ValueError(f"{event} is not later than the previous study's flood dates.")
        # The publisher names its AOI column tile_id and its tile number bbox_id.
        source_id = f"{event}-{row['tile_id']}-{row['bbox_id']}"
        pre, post = row["s1_pre_products"], row["s1_post_products"]
        selected_members = remote.get(source_id, {})
        if len(pre) != 1 or len(post) != 1 or set(selected_members) != {"pre", "post", "label"}:
            exclusions["incomplete_components"] += 1
            continue
        launch, observe = source_time(pre[0]), source_time(post[0])
        # A strict antecedent day follows the previous Kuro Siwo study.
        if not launch.date() < stamp.date() <= observe.date():
            exclusions["incompatible_acquisition_dates"] += 1
            continue
        if (f"_{launch:%Y%m%dT%H%M%S}.tif" not in selected_members["pre"]["member"] or
                f"_{observe:%Y%m%dT%H%M%S}.tif" not in selected_members["post"]["member"]):
            exclusions["filename_catalog_timestamp_disagreement"] += 1
            continue
        eligible[event].append({
            "event": event, "tile": source_id, "aoi": row["tile_id"],
            "event_time": stamp.isoformat(), "countries": row["countries"], "utm_crs": row["utm_crs"],
            "pre_product": pre[0], "post_product": post[0],
            "pre_time": launch.isoformat(), "post_time": observe.isoformat(),
            "members": selected_members,
        })
    source_rows = []
    for event, candidates in sorted(eligible.items()):
        ranked = sorted(candidates, key=lambda row: sha(f"geoid-kuro-3class-v1|{row['tile']}".encode()))
        seen = set()
        diversity, remainder = [], []
        for row in ranked:
            aoi = row["aoi"]
            (remainder if aoi in seen else diversity).append(row)
            seen.add(aoi)
        source_rows.extend((diversity + remainder)[:SOURCES_PER_ACTIVATION])
    if len(eligible) < 2:
        raise ValueError("Fewer than two independent activations meet date and band requirements.")
    if len({row["tile"] for row in source_rows}) != len(source_rows):
        raise ValueError("Source tile identifiers are duplicated.")
    plan_record = {
        "created_utc": kuro.now(), "publisher": REPO, "revision": REVISION,
        "publisher_hashes": {name: kuro.file_hash(HERE / name) for name in (CATALOG, INDEX)},
        "selection": "Up to two source tiles per activation chosen by ascending SHA-256 of the source tile ID with a fixed project salt, preferring distinct areas of interest. Chronology and complete members establish eligibility. Every source contributes the non-overlapping 4 × 4 grid of 224 × 224 crops centered on its published 1024 × 1024 grid. No annotation values or model outputs determine sample membership.",
        "native_crop_starts": list(CROP_STARTS),
        "all_external_activations": sorted(events),
        "eligible_source_counts": {event: len(rows) for event, rows in sorted(eligible.items())},
        "excluded_source_counts": dict(exclusions),
        "prior_kuro_activations": sorted(previous_events),
        "latest_previously_evaluated_kuro_event_date": previous_last_date,
        "overlap_with_previously_evaluated_activations": [],
        "source_tiles": source_rows,
    }
    kuro.write_json(existing, plan_record)
    print(f"Frozen {len(source_rows)} source tiles across {len(eligible)} 2026 flood activations by metadata alone.", flush=True)


def fetch(member):
    begin = member["offset"]
    end = begin + member["length"] - 1
    if not hasattr(SESSION, "http"):
        SESSION.http = requests.Session()
    headers = {"Range": f"bytes={begin}-{end}", "Accept-Encoding": "identity"}
    for attempt in range(4):
        try:
            with SESSION.http.get(
                BASE + member["shard"], params={"range_start": begin},
                headers=headers, stream=True, timeout=(12, 40),
            ) as response:
                if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {begin}-{end}/"):
                    raise ValueError(f"{response.status_code} invalid response for {member['member']}.")
                body = response.content
            if len(body) != member["length"] or sha(body) != member["sha256"]:
                raise ValueError(f"Byte range hash differs for {member['member']}.")
            return body
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(0.5 * 2**attempt)
    raise RuntimeError("Range retrieval failed.")


def raster_info(row, role):
    try:
        from rasterio.io import MemoryFile
    except ModuleNotFoundError as error:
        if error.name != "rasterio":
            raise
        sys.path.insert(0, str(ROOT.parent / "course_flood_mapping/.deps"))
        from rasterio.io import MemoryFile
    member = row["members"][role]
    body = fetch(member)
    with MemoryFile(body) as memory, memory.open() as raster:
        grid = list(raster.transform)
        if raster.shape != (1024, 1024) or str(raster.crs) != row["utm_crs"]:
            raise ValueError(f"Unexpected source grid for {member['member']}.")
        if not np.allclose((abs(grid[0]), abs(grid[4]), grid[1], grid[3]), (10, 10, 0, 0), rtol=1e-6, atol=1e-6):
            raise ValueError(f"Expected 10 m aligned pixels for {member['member']}, found {grid}.")
        if role != "label":
            descriptions = tuple(name.upper() if name else name for name in raster.descriptions)
            if descriptions != ("VV", "VH") or raster.dtypes != ("float32", "float32"):
                raise ValueError(f"Expected VV/VH linear sigma0 for {member['member']}.")
            products = json.loads(raster.tags()["SOURCE_PRODUCTS"])
            if products != [row[f"{role}_product"]]:
                raise ValueError(f"Source product metadata differ for {member['member']}.")
            values = raster.read(masked=True).filled(np.nan)
        else:
            if raster.count != 1 or raster.dtypes != ("uint8",):
                raise ValueError(f"Expected a single 8-bit label raster for {member['member']}.")
            values = raster.read(1)
            if not np.isin(values, (0, 1, 2, 255)).all():
                raise ValueError(f"Unexpected label class in {member['member']}.")
    return values, grid


def on_crops(values):
    for top in CROP_STARTS:
        for left in CROP_STARTS:
            yield top, left, values[..., top:top+CROP_SIZE, left:left+CROP_SIZE]


def fetch_inputs(row):
    before, before_grid = raster_info(row, "pre")
    after, after_grid = raster_info(row, "post")
    if not np.allclose(before_grid, after_grid, rtol=0, atol=1e-6):
        raise ValueError(f"Radar grids differ in source {row['tile']}.")
    pooled, masks, stamps = [], [], []
    for top, left, crop in on_crops(np.concatenate([before, after], axis=0)):
        radar, native_support = kuro.pool_radar(crop)
        key = f"{row['tile']}_r{top}_c{left}"
        if native_support.reshape(112, 2, 112, 2).sum((1, 3)).max() >= 2:
            stamps.append(key)
            pooled.append(radar)
            masks.append(native_support)
    return pooled, masks, stamps, before_grid


def inputs(workers):
    if (HERE / "receipt.json").exists():
        raise ValueError("This cohort is sealed. Use verify or rebuild in a separate project copy.")
    selected = read_json(HERE / "roster.json")["source_tiles"]
    radar, support, ids, events, grids = [], [], [], [], {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, (x, mask, keys, grid) in zip(selected, pool.map(fetch_inputs, selected), strict=True):
            radar.extend(x)
            support.extend(mask)
            ids.extend(keys)
            events.extend([row["event"]] * len(keys))
            grids[row["tile"]] = grid
            print(f"{row['tile']}: {len(keys)} model-ready paired radar crops.", flush=True)
    if len(set(events)) < 2 or len(ids) != len(set(ids)):
        raise ValueError("Inputs do not retain an independent multi-flood cohort with unique IDs.")
    kuro.write_npz(HERE / "tiles.npz", x=np.stack(radar), tile_id=np.asarray(ids), event=np.asarray(events))
    kuro.write_npz(HERE / "native_support.npz", masks=np.stack(support), tile_id=np.asarray(ids))
    kuro.write_json(HERE / "input_grids.json", grids)
    print(f"Model-ready radar: {len(radar)} crops and {len(set(events))} independent whole activations.", flush=True)


def footprint_check(selected, grids):
    try:
        from rasterio.transform import Affine, array_bounds
    except ModuleNotFoundError as error:
        if error.name != "rasterio":
            raise
        sys.path.insert(0, str(ROOT.parent / "course_flood_mapping/.deps"))
        from rasterio.transform import Affine, array_bounds
    from rasterio.warp import transform_bounds

    published = read_json(ROOT / "data/receipt.json")["tiles"] + read_json(ROOT / "recall/data/roster.json")["tiles"]
    original = []
    for row in published:
        xy = np.array(re.findall(r"-?\d+(?:\.\d+)?", row["geom_3857"]), dtype=float).reshape(-1, 2)
        original.append((*xy.min(axis=0), *xy.max(axis=0)))
    original = np.asarray(original)
    overlapping = []
    for row in selected:
        extent = array_bounds(1024, 1024, Affine(*grids[row["tile"]][:6]))
        left, bottom, right, top = transform_bounds(row["utm_crs"], "EPSG:3857", *extent)
        intersection = ((original[:, 0] < right) & (original[:, 1] < top) &
                        (left < original[:, 2]) & (bottom < original[:, 3]))
        if intersection.any():
            overlapping.append(row["tile"])
    return {
        "method": "Bounding-box intersection in EPSG:3857 with every previous Kuro study footprint.",
        "prior_kuro_tiles_compared": len(original),
        "external_tiles_with_possible_geographic_overlap": overlapping,
        "last_previous_kuro_radar_acquisition": max(row["after_date"] for row in published),
        "first_external_radar_acquisition": min(row["pre_time"] for row in selected),
    }


def labels(workers):
    if (HERE / "receipt.json").exists():
        raise ValueError("This cohort is sealed. Use verify or rebuild in a separate project copy.")
    roster = read_json(HERE / "roster.json")
    grids = read_json(HERE / "input_grids.json")
    selected = roster["source_tiles"]
    with np.load(HERE / "tiles.npz", allow_pickle=False) as data:
        ids, events = data["tile_id"], data["event"]
    with np.load(HERE / "native_support.npz", allow_pickle=False) as native:
        if not np.array_equal(native["tile_id"], ids):
            raise ValueError("Native support and model-ready radar IDs differ.")
        support = dict(zip(ids, native["masks"], strict=True))
    pooled = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, (y, grid) in zip(selected, pool.map(lambda row: raster_info(row, "label"), selected), strict=True):
            if not np.allclose(grid, grids[row["tile"]], rtol=0, atol=1e-6):
                raise ValueError(f"Label and radar grids differ for {row['tile']}.")
            for top, left, crop in on_crops(y):
                key = f"{row['tile']}_r{top}_c{left}"
                if key in support:
                    pooled[key] = kuro.pool_label(crop, crop != 255, support[key])
    kuro.write_npz(HERE / "labels.npz", y=np.stack([pooled[key] for key in ids]), tile_id=ids, event=events)
    summary = {
        "created_utc": kuro.now(), "publisher": REPO, "revision": REVISION,
        "files": {name: kuro.file_hash(HERE / name) for name in (
            "tiles.npz", "labels.npz", "roster.json", "input_grids.json", CATALOG, INDEX)},
        "layout": {
            "shape": [len(ids), 4, 112, 112],
            "band_order": ["before_vv", "before_vh", "after_vv", "after_vh"],
            "units": "linear sigma0 converted to dB before 2 × 2 mean pooling on common paired support",
            "reference": {"ignore": -1, "land": 0, "permanent_water": 1, "new_flood": 2},
            "label_processing": "Strict 2 × 2 majority from at least two paired-radar-supported labeled native pixels. Publisher 255 and tied or insufficient cells become -1.",
        },
        "event_counts": dict(Counter(events.tolist())),
        "regions": {row["event"]: row["countries"] for row in selected},
        "date_ranges": {
            "external_min": min(row["event_time"] for row in selected),
            "external_max": max(row["event_time"] for row in selected),
            "previous_kuro_latest": roster["latest_previously_evaluated_kuro_event_date"],
        },
        "prior_activation_overlap": roster["overlap_with_previously_evaluated_activations"],
        "geographic_overlap": footprint_check(selected, grids),
        "sample_coverage": "Entire activations held out. Scoring covers a deterministic spatial sample within each activation.",
        "attribution": "GEOID-Flood v1.1 compilation and label suite, CC BY 4.0. Contains modified Copernicus Sentinel-1 data and Copernicus EMS Rapid Mapping products, © European Union.",
    }
    kuro.write_json(HERE / "receipt.json", summary)
    print(f"Independent reference archive: {len(ids)} model-grid masks across {len(set(events))} flood activations.", flush=True)


def verify():
    receipt = read_json(HERE / "receipt.json")
    roster = read_json(HERE / "roster.json")
    grids = read_json(HERE / "input_grids.json")
    if any(kuro.file_hash(HERE / name) != digest for name, digest in receipt["files"].items()):
        raise ValueError("A packaged archive or metadata fingerprint changed.")
    with np.load(HERE / "tiles.npz", allow_pickle=False) as radar, np.load(HERE / "labels.npz", allow_pickle=False) as reference:
        if set(radar.files) != {"x", "tile_id", "event"} or set(reference.files) != {"y", "tile_id", "event"}:
            raise ValueError("Expected strictly separate input and reference archives.")
        for key in ("tile_id", "event"):
            np.testing.assert_array_equal(radar[key], reference[key])
        ids, events, x, y = radar["tile_id"], radar["event"], radar["x"], reference["y"]
        if len(set(ids)) != len(ids) or dict(Counter(events)) != receipt["event_counts"]:
            raise ValueError("The sample has duplicate tile IDs or changed event counts.")
        if x.shape != tuple(receipt["layout"]["shape"]) or y.shape != (len(ids), *x.shape[-2:]):
            raise ValueError("Model input and reference grid dimensions differ.")
        if not np.isin(y, (-1, 0, 1, 2)).all() or ((y >= 0) & ~np.isfinite(x).all(axis=1)).any():
            raise ValueError("Reference values or aligned paired support are invalid.")
    geo = footprint_check(roster["source_tiles"], grids)
    if geo.pop("last_previous_kuro_radar_acquisition") >= geo.pop("first_external_radar_acquisition"):
        raise ValueError("The two radar acquisition time windows are not fully separated.")
    qa = {
        "file_hashes_verified": True,
        "tile_event_keys_aligned": True,
        f"all_{len(ids)}_tiles_distinct": True,
        "label_values_and_paired_support_verified": True,
        "possible_reuse_of_original_events": roster["overlap_with_previously_evaluated_activations"],
        **geo,
    }
    qa_path = HERE / "qa.json"
    if not qa_path.exists():
        kuro.write_json(qa_path, qa)
    elif read_json(qa_path) != qa:
        raise ValueError("Current data integrity checks differ from the frozen QA record.")
    print(f"Verified {len(ids)} candidate crops on common radar/reference grids.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "inputs", "labels", "verify", "all"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.phase == "plan":
        plan()
    elif args.phase == "inputs":
        inputs(args.workers)
    elif args.phase == "labels":
        labels(args.workers)
    elif args.phase == "verify":
        verify()
    else:
        plan()
        inputs(args.workers)
        labels(args.workers)
        verify()
