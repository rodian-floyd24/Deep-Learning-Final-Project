"""Acquire a fresh, date- and geography-separated GEOID-Flood test cohort."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import json
import math
from pathlib import Path
import re
import struct
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = ROOT / "multiclass/fresh_data"
sys.path.insert(0, str(PREVIOUS))
import acquire_geoid as geoid

kuro = geoid.kuro
CATALOG = HERE / "tile_catalog.parquet"
INDEX = PREVIOUS / "shard_index.json.gz"
ROSTER = HERE / "roster.json"
RADAR_RECEIPT = HERE / "radar_receipt.json"
LABEL_RECEIPT = HERE / "receipt.json"
ISSUE = HERE.parent / "results/issue.json"
FORECASTS = ISSUE.with_name("forecasts.npz")
TARGET_EVENTS = 8
N_SOURCE = 2
EVENT_GAP_DAYS = 7
EVENT_GAP_KM = 750
CROPS = tuple(
    (top, left) for i, top in enumerate(geoid.CROP_STARTS) for j, left in enumerate(geoid.CROP_STARTS)
    if (i + j) % 4 != 3
)


def json_at(path):
    return json.loads(path.read_text())


def raster_backend():
    """Use the same optional Rasterio installation as the prior evaluation."""
    try:
        import rasterio
    except ModuleNotFoundError as error:
        if error.name != "rasterio":
            raise
        sys.path.insert(0, str(ROOT.parent / "course_flood_mapping/.deps"))
        import rasterio
    return rasterio


def catalog_extent(geometry):
    """Read the footprint bounds in a published WKB Polygon."""
    byte_order = "<" if geometry[0] else ">"
    polygon, ring_count = struct.unpack_from(byte_order + "II", geometry, 1)
    if polygon != 3 or ring_count < 1:
        raise ValueError("Expected the published tile footprint to be encoded as a WKB Polygon.")
    vertex_count = struct.unpack_from(byte_order + "I", geometry, 9)[0]
    points = np.frombuffer(geometry, dtype=byte_order + "f8", count=2 * vertex_count, offset=13).reshape(-1, 2)
    return (*points.min(axis=0), *points.max(axis=0))


def intersects(extent, bounds):
    if len(bounds) == 0:
        return False
    left, bottom, right, top = extent
    return bool(((bounds[:, 0] < right) & (bounds[:, 1] < top) &
                 (left < bounds[:, 2]) & (bottom < bounds[:, 3])).any())


def center(bounds):
    return (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2


def distance_km(a, b):
    lon_a, lat_a = map(math.radians, a)
    lon_b, lat_b = map(math.radians, b)
    root = math.sin((lat_a - lat_b) / 2)**2 + math.cos(lat_a) * math.cos(lat_b) * math.sin((lon_a - lon_b) / 2)**2
    return 6371 * 2 * math.asin(min(1, math.sqrt(root)))


def related(location, stamp, earlier):
    return any(
        abs((stamp - at).total_seconds()) <= EVENT_GAP_DAYS * 86400 and distance_km(location, point) <= EVENT_GAP_KM
        for at, point in earlier
    )


def existing():
    rasterio = raster_backend()
    from rasterio.warp import transform_bounds

    base = json_at(ROOT / "data/receipt.json")["tiles"]
    recall = json_at(ROOT / "recall/data/roster.json")["tiles"]
    old = base + recall
    old_geoid = json_at(PREVIOUS / "roster.json")["source_tiles"]
    grids = json_at(PREVIOUS / "input_grids.json")
    footprints, old_geoid_events, products = [], [], set()
    for tile in old:
        wkt = re.findall(r"-?\d+(?:\.\d+)?", tile["geom_3857"])
        xy = np.asarray(wkt, dtype=float).reshape(-1, 2)
        footprints.append((*xy.min(axis=0), *xy.max(axis=0)))
    for tile in old_geoid:
        extent = rasterio.transform.array_bounds(1024, 1024, rasterio.Affine(*grids[tile["tile"]][:6]))
        footprints.append(transform_bounds(tile["utm_crs"], "EPSG:3857", *extent))
        old_geoid_events.append(
            (datetime.fromisoformat(tile["event_time"]), center(transform_bounds(tile["utm_crs"], "EPSG:4326", *extent)))
        )
        products.update((tile["pre_product"], tile["post_product"]))
    forbidden = {f"EMSR{row['event']}" for row in old} | {row["event"] for row in old_geoid}
    return np.asarray(footprints), old_geoid_events, products, forbidden, max(row["event_date"] for row in old)


def members():
    indexed = defaultdict(dict)
    with gzip.open(INDEX, "rt") as handle:
        index = json.load(handle)
    for shard in index["shards"]:
        path = shard["path"]
        if not path.startswith("geoid-flood/shards/") or not ("/s1grd/" in path or "/label/" in path):
            continue
        for name, (offset, n_bytes, digest) in zip(shard["members"], shard["member_index"], strict=True):
            key = re.fullmatch(
                r"(EMSR\d+-\d+-\d+)_(s1grd_(pre|post)_\d{8}T\d{6}|label)\.tif", Path(name).name,
            )
            if key is None:
                raise ValueError(f"Unexpected publisher member name in {path}: {name}")
            tile, _, role = key.groups()
            role = role or "label"
            if role in indexed[tile]:
                raise ValueError(f"Ambiguous {role} for source {tile}.")
            indexed[tile][role] = {
                "shard": path, "member": name, "offset": offset, "length": n_bytes, "sha256": digest,
            }
    return indexed


def plan():
    import pyarrow.parquet as parquet

    if ROSTER.exists():
        raise ValueError("The new GEOID evaluation roster is already frozen.")
    old_boxes, nearby_previous, products, forbidden, latest_kuro = existing()
    from rasterio.warp import transform_bounds

    remote = members()
    columns = ["event_id", "tile_id", "bbox_id", "event_time", "countries", "utm_crs",
               "split", "geometry", "s1_pre_products", "s1_post_products"]
    rows = parquet.read_table(CATALOG, columns=columns).to_pylist()
    eligible, exclusions = defaultdict(list), Counter()
    for packed in rows:
        event = packed["event_id"]
        date = packed["event_time"]
        if not date or date[:10] <= latest_kuro or event in forbidden:
            exclusions["previous_or_not_later_than_kuro"] += 1
            continue
        source_id = f"{event}-{packed['tile_id']}-{packed['bbox_id']}"
        available = remote.get(source_id, {})
        pre, post = packed["s1_pre_products"], packed["s1_post_products"]
        if len(pre) != 1 or len(post) != 1 or set(available) != {"pre", "post", "label"}:
            exclusions["incomplete_scenes_or_references"] += 1
            continue
        if any(member["shard"].split("/")[2] != packed["split"] for member in available.values()):
            raise ValueError(f"Catalogue split and index differ for {source_id}")
        if pre[0] in products or post[0] in products:
            exclusions["prior_scene_reuse"] += 1
            continue
        stamp = datetime.fromisoformat(date)
        launch, observe = geoid.source_time(pre[0]), geoid.source_time(post[0])
        if not launch.date() < stamp.date() <= observe.date():
            exclusions["acquisition_date_order"] += 1
            continue
        if (f"_{launch:%Y%m%dT%H%M%S}.tif" not in available["pre"]["member"] or
                f"_{observe:%Y%m%dT%H%M%S}.tif" not in available["post"]["member"]):
            exclusions["filename_catalog_timestamp_disagreement"] += 1
            continue
        longitude_latitude = catalog_extent(packed["geometry"])
        bbox = transform_bounds("EPSG:4326", "EPSG:3857", *longitude_latitude)
        if intersects(bbox, old_boxes):
            exclusions["possible_prior_terrain_overlap"] += 1
            continue
        if related(center(longitude_latitude), stamp, nearby_previous):
            exclusions["near_prior_event_in_time_and_space"] += 1
            continue
        eligible[event].append({
            "event": event, "tile": source_id, "aoi": packed["tile_id"],
            "event_time": stamp.isoformat(), "countries": packed["countries"], "utm_crs": packed["utm_crs"],
            "publisher_split": packed["split"], "catalogue_bounds_wgs84": longitude_latitude,
            "pre_product": pre[0], "post_product": post[0],
            "pre_time": launch.isoformat(), "post_time": observe.isoformat(), "members": available,
        })
    selected, selected_events, event_neighbors = [], [], []
    newest = sorted(eligible, key=lambda event: (eligible[event][0]["event_time"], event), reverse=True)
    for event in newest:
        candidates = eligible[event]
        if any(related(center(row["catalogue_bounds_wgs84"]), datetime.fromisoformat(row["event_time"]),
                       event_neighbors) for row in candidates):
            exclusions["possible_repeat_weather_system_in_new_cohort"] += 1
            continue
        ranked = sorted(candidates, key=lambda row: geoid.sha(f"weighted-v1|{row['tile']}".encode()))
        seen, distinct, remainder = set(), [], []
        for row in ranked:
            (remainder if row["aoi"] in seen else distinct).append(row)
            seen.add(row["aoi"])
        valid = []
        for row in distinct + remainder:
            bounding = np.asarray([x["catalogue_bounds_wgs84"] for x in valid + selected])
            if intersects(row["catalogue_bounds_wgs84"], bounding):
                continue
            valid.append(row)
            if len(valid) == N_SOURCE:
                break
        if len(valid) < N_SOURCE:
            exclusions["too_few_nonoverlapping_sources"] += 1
            continue
        selected_events.append(event)
        selected.extend(valid)
        event_neighbors.extend(
            (datetime.fromisoformat(r["event_time"]), center(r["catalogue_bounds_wgs84"])) for r in candidates
        )
        if len(selected_events) == TARGET_EVENTS:
            break
    if len(selected_events) < TARGET_EVENTS:
        raise ValueError(f"Found only {len(selected_events)} eligible new events.")
    record = {
        "created_utc": kuro.now(), "publisher": geoid.REPO, "revision": geoid.REVISION,
        "publisher_catalogue_tree": "geoid-flood",
        "publisher_hashes": {CATALOG.name: kuro.file_hash(CATALOG), INDEX.name: kuro.file_hash(INDEX)},
        "selection": "Rank eligible activation dates newest first. Use one activation per plausible regional episode (within seven days and 750 km). Select two hash-ranked nonoverlapping source footprints per event, preferring different areas of interest. The same twelve evenly distributed nonoverlapping crops are used per source. Membership uses catalogue geometry and radar metadata only.",
        "native_crops": CROPS, "excluded_counts": dict(exclusions),
        "ordered_events": selected_events,
        "latest_kuro_event": latest_kuro,
        "prior_activation_overlap": sorted(set(selected_events) & forbidden),
        "source_tiles": selected,
    }
    kuro.write_json(ROSTER, record)
    for event in selected_events:
        a = eligible[event][0]
        print(event, a["event_time"], a["countries"], len(eligible[event]), "eligible source footprints", flush=True)


def inputs(workers):
    if RADAR_RECEIPT.exists():
        raise ValueError("The independent radar inputs are already frozen.")
    roster = json_at(ROSTER)
    selected = roster["source_tiles"]
    old_boxes, _, _, _, latest_kuro = existing()
    rasterio = raster_backend()
    from rasterio.warp import transform_bounds

    radar, support, ids, events, grids, full_extents = [], [], [], [], {}, []
    crop_suffixes = {f"_r{top}_c{left}" for top, left in CROPS}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, (x, masks, keys, grid) in zip(selected, pool.map(geoid.fetch_inputs, selected), strict=True):
            extent = rasterio.transform.array_bounds(1024, 1024, rasterio.Affine(*grid[:6]))
            in_mercator = transform_bounds(row["utm_crs"], "EPSG:3857", *extent)
            # A tiny absolute tolerance removes floating-point ambiguity at touching UTM edges.
            inset = (in_mercator[0] + 0.1, in_mercator[1] + 0.1, in_mercator[2] - 0.1, in_mercator[3] - 0.1)
            if intersects(inset, old_boxes):
                raise ValueError(f"Actual radar footprint intersects a previously used area: {row['tile']}")
            full_extents.append({"tile": row["tile"], "bounds_epsg3857": in_mercator})
            grids[row["tile"]] = grid
            start = len(radar)
            for a, mask, key in zip(x, masks, keys, strict=True):
                if key.removeprefix(row["tile"]) not in crop_suffixes:
                    continue
                radar.append(a)
                support.append(mask)
                ids.append(key)
                events.append(row["event"])
            print(row["tile"], len(radar) - start, "radar crops", flush=True)
    if len(set(events)) != TARGET_EVENTS or len(set(ids)) != len(ids):
        raise ValueError("Missing an independent whole activation or repeated tile identifiers.")
    kuro.write_npz(HERE / "tiles.npz", x=np.stack(radar), tile_id=np.asarray(ids), event=np.asarray(events))
    kuro.write_npz(HERE / "native_support.npz", masks=np.stack(support), tile_id=np.asarray(ids))
    kuro.write_json(HERE / "input_grids.json", grids)
    qa = {
        "geographic_screen": "Actual radar source boundaries against all previously sampled Kuro and past GEOID footprints.",
        "prior_parent_footprints_compared": len(old_boxes),
        "possible_overlap": [], "external_parent_footprints": full_extents,
        "labels_decoded": False,
    }
    kuro.write_json(HERE / "qa.json", qa)
    packed = ("tiles.npz", "roster.json", "input_grids.json", "native_support.npz", CATALOG.name, "qa.json")
    receipt = {
        "created_utc": kuro.now(), "publisher": geoid.REPO, "revision": geoid.REVISION,
        "files": {name: kuro.file_hash(HERE / name) for name in packed},
        "event_counts": dict(Counter(events)), "regions": {row["event"]: row["countries"] for row in selected},
        "dates": {"earliest": min(row["event_time"] for row in selected), "latest": max(row["event_time"] for row in selected),
                  "latest_kuro": latest_kuro},
        "prior_activation_overlap": [], "geographic_overlap": [], "labels_decoded": False,
    }
    kuro.write_json(RADAR_RECEIPT, receipt)
    print(f"Frozen {len(ids)} model-grid inputs across {len(set(events))} independent whole activations.", flush=True)


def verify_files(record):
    for name, expected in record["files"].items():
        if kuro.file_hash(HERE / name) != expected:
            raise ValueError(f"Frozen cohort fingerprint changed: {name}")


def labels(workers):
    if LABEL_RECEIPT.exists():
        raise ValueError("The independent reference labels are already frozen.")
    source = json_at(RADAR_RECEIPT)
    verify_files(source)
    issued = json_at(ISSUE)
    if (issued["test_labels_read"] is not False or
            issued["input_sha256"] != source["files"]["tiles.npz"] or
            issued["roster_sha256"] != source["files"]["roster.json"] or
            issued["radar_receipt_sha256"] != kuro.file_hash(RADAR_RECEIPT) or
            issued["forecast_sha256"] != kuro.file_hash(FORECASTS) or
            datetime.fromisoformat(issued["issued_utc"]) < datetime.fromisoformat(source["created_utc"])):
        raise ValueError("The forecast issue does not match the frozen radar cohort.")
    raster_backend()
    selected = json_at(ROSTER)["source_tiles"]
    grids = json_at(HERE / "input_grids.json")
    with np.load(HERE / "tiles.npz", allow_pickle=False) as data:
        ids, events = data["tile_id"], data["event"]
    with np.load(HERE / "native_support.npz", allow_pickle=False) as native:
        if not np.array_equal(native["tile_id"], ids):
            raise ValueError("Native support and radar IDs differ.")
        supports = dict(zip(ids, native["masks"], strict=True))
    pooled = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, (y, grid) in zip(selected, pool.map(lambda row: geoid.raster_info(row, "label"), selected), strict=True):
            if not np.allclose(grid, grids[row["tile"]], rtol=0, atol=1e-6):
                raise ValueError(f"Label and radar grids differ for {row['tile']}.")
            for top, left, crop in geoid.on_crops(y):
                key = f"{row['tile']}_r{top}_c{left}"
                if key in supports:
                    pooled[key] = kuro.pool_label(crop, crop != 255, supports[key])
    y = np.stack([pooled[key] for key in ids])
    with np.load(HERE / "tiles.npz", allow_pickle=False) as data:
        if np.any((y >= 0) & ~np.isfinite(data["x"]).all(axis=1)):
            raise ValueError("A reference cell extends beyond the common paired radar support.")
    kuro.write_npz(HERE / "labels.npz", y=y, tile_id=ids, event=events)
    digest = kuro.file_hash(HERE / "labels.npz")
    receipt = {
        **source, "created_utc": kuro.now(), "labels_decoded": True,
        "files": {**source["files"], "labels.npz": digest},
        "radar_receipt_sha256": kuro.file_hash(RADAR_RECEIPT), "issue_sha256": kuro.file_hash(ISSUE),
        "classes": {"ignored": -1, "dry_land": 0, "permanent_water": 1, "new_flood": 2},
        "label_preprocessing": "Use the strict majority among jointly supported native labels in each 2 × 2 cell.",
        "attribution": "GEOID-Flood v1.1 compilation and labels, CC BY 4.0. Modified Copernicus Sentinel-1 and Copernicus EMS Rapid Mapping products, © European Union.",
    }
    kuro.write_json(LABEL_RECEIPT, receipt)
    print(f"Opened reference masks only after forecast issue for {len(ids)} radar crops.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "inputs", "labels"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.phase == "plan":
        plan()
    elif args.phase == "inputs":
        inputs(args.workers)
    else:
        labels(args.workers)
