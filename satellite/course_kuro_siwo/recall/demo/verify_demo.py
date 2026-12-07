"""Check the recall-study predictor against predictions frozen on held-out Kuro Siwo floods."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import acquire

DATA = ROOT / "recall/data"
RESULTS = ROOT / "recall/results"
NATIVE = HERE / "native"
ARMS = {
    "after_only": "spatial_post",
    "before_and_after": "spatial_paired",
}
EXAMPLES = {
    "france": "cc282269-907b-5d6b-b3d7-99e82cfb8001",
    "peru": "ad79126b-eea7-5cc1-80f2-b2e8b2db0610",
}


def read_json(path):
    return json.loads(path.read_text())


def check_sha256(path, expected):
    actual = acquire.file_hash(path)
    if actual != expected:
        raise ValueError(f"Frozen input hash differs: {path}.")
    return actual


def raster_backend():
    try:
        import rasterio
    except ModuleNotFoundError as error:
        if error.name != "rasterio":
            raise
        sys.path.insert(0, str(ROOT.parent / "course_flood_mapping/.deps"))
        import rasterio
    return rasterio


def bounds_for(row):
    number_pattern = r"-?\d+(?:\.\d+)?"
    polygon = re.fullmatch(r"POLYGON \(\((.*)\)\)", row["geom_3857"])
    if polygon is None:
        raise ValueError("Expected the rectangular publisher footprint.")
    coordinates = np.array([float(value) for value in re.findall(number_pattern, polygon[1])]).reshape(-1, 2)
    west, south = coordinates.min(axis=0)
    east, north = coordinates.max(axis=0)
    corners = {(west, south), (west, north), (east, south), (east, north)}
    if len(coordinates) != 5 or not np.array_equal(coordinates[0], coordinates[-1]) or set(map(tuple, coordinates)) != corners:
        raise ValueError("The publisher footprint must be a closed, axis-aligned rectangle.")
    return (west, south, east, north)


def fetch_native(rasterio, name, row, shard, paths):
    body = acquire.get_range(shard, row["start"], acquire.SAMPLE)
    contents = acquire.files_for(body, 0, row["prefix"])
    if contents is None:
        raise ValueError(f"Original native source is incomplete for {name}.")
    source_meta = acquire.info_meta(json.loads(contents["info.json"]))
    if any(value != row[key] for key, value in source_meta.items()):
        raise ValueError(f"Native source metadata differs from the frozen roster for {name}.")
    transform = rasterio.transform.from_bounds(*bounds_for(row), 224, 224)
    with TemporaryDirectory(dir=NATIVE) as directory:
        for path, product in zip(paths, (row["before_product"], "flood"), strict=True):
            power = np.stack([acquire.as_array(contents[f"{product}_{band}.npy"]) for band in ("vv", "vh")])
            temporary = Path(directory) / path.name
            with rasterio.open(temporary, "w", driver="GTiff", width=224, height=224, count=2,
                               dtype="float32", crs="EPSG:3857", transform=transform,
                               nodata=np.nan, compress="deflate") as output:
                output.write(power)
                output.set_band_description(1, "VV linear power")
                output.set_band_description(2, "VH linear power")
                output.update_tags(source=acquire.BASE + row["shard"], archive_offset=row["start"],
                                   record=row["prefix"], tile_id=row["tile_id"])
            temporary.replace(path)
    return {
        "byte_range": [row["start"], row["start"] + len(body) - 1],
        "range_sha256": hashlib.sha256(body).hexdigest(),
    }


def prepare_native(rasterio, name, row, shard, archive_tile):
    paths = [NATIVE / f"{name}_{scene}_vv_vh.tif" for scene in ("before", "after")]
    cache_receipt = NATIVE / f"{name}_source.json"
    if not all(path.is_file() for path in [*paths, cache_receipt]):
        source = fetch_native(rasterio, name, row, shard, paths)
        acquire.write_json(cache_receipt, {
            "revision": acquire.VERSION,
            "shard": row["shard"], "metadata": row, **source,
            "input_sha256": {path.name: acquire.file_hash(path) for path in paths},
        })
    source = read_json(cache_receipt)
    assert source["revision"] == acquire.VERSION and source["metadata"] == row
    for path in paths:
        check_sha256(path, source["input_sha256"][path.name])
    power = []
    for path in paths:
        with rasterio.open(path) as frame:
            assert frame.crs.to_epsg() == 3857 and frame.shape == (224, 224) and frame.count == 2
            np.testing.assert_array_equal(frame.bounds, bounds_for(row))
            power.append(frame.read(masked=True, out_dtype="float32").filled(np.nan))
    pooled, _ = acquire.pool_radar(np.concatenate(power))
    np.testing.assert_array_equal(pooled, archive_tile, err_msg=f"{name} native pooling")
    print(f"{name}: native VV/VH sources exactly reproduce the held-out prepared tile.", flush=True)
    return paths, source


def run_cli(*arguments):
    subprocess.run([sys.executable, str(ROOT / "predict.py"), *map(str, arguments)],
                   cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True)


def expected_tile(scores, support, threshold):
    mask = np.where(support, scores >= np.float32(threshold), -1).astype(np.int8)
    return scores, mask


def check_prepared(tile_id, archive, scratch, expected):
    path = scratch / f"{tile_id}.npz"
    run_cli("--recall-study", "both", "--input", archive, "--tile-id", tile_id, "--output", path)
    with np.load(path, allow_pickle=False) as actual:
        for label, (score, mask) in expected.items():
            np.testing.assert_array_equal(actual[f"{label}_score"], score, err_msg=f"{tile_id} {label} score")
            np.testing.assert_array_equal(actual[f"{label}_flood_mask"], mask, err_msg=f"{tile_id} {label} mask")


def check_geotiff(rasterio, paths, scratch, name, expected):
    from affine import Affine
    before, after = paths
    temporary = scratch / f"{name}_boosting_comparison.tif"
    run_cli("--recall-study", "both", "--pre", before, "--post", after, "--output", temporary)
    with rasterio.open(temporary) as actual, rasterio.open(after) as native:
        assert actual.count == 4 and actual.shape == (112, 112)
        assert actual.crs == native.crs and actual.bounds == native.bounds
        assert actual.transform == native.transform * Affine.scale(2)
        assert actual.nodata == -9999
        for index, (label, (score, mask)) in enumerate(expected.items()):
            region = mask >= 0
            np.testing.assert_array_equal(actual.read(index * 2 + 1), np.where(region, score, -9999),
                                          err_msg=f"{name} {label} GeoTIFF score")
            np.testing.assert_array_equal(actual.read(index * 2 + 2), np.where(region, mask, -9999),
                                          err_msg=f"{name} {label} GeoTIFF mask")
        descriptions = actual.descriptions
    output = HERE / temporary.name
    temporary.replace(output)
    return {"output": output.name, "output_sha256": acquire.file_hash(output),
            "dimensions": [112, 112], "crs": "EPSG:3857", "band_descriptions": descriptions}


def source_contract():
    source = read_json(DATA / "receipt.json")
    issue = read_json(RESULTS / "fresh_issue.json")
    archived = DATA / "fresh_tiles.npz"
    files = {
        archived: source["files"][archived.name],
        DATA / "roster.json": source["files"]["roster.json"],
        ROOT / "recall/validation_freeze.json": issue["validation_freeze_sha256"],
        RESULTS / "fresh_forecasts.npz": issue["forecast_sha256"],
    }
    hashes = {str(path.relative_to(ROOT)): check_sha256(path, sha256) for path, sha256 in files.items()}
    validation = read_json(ROOT / "recall/validation_freeze.json")
    thresholds = {arm: validation["arms"][arm]["threshold"] for arm in ARMS.values()}
    if any(issue["thresholds"][arm] != value for arm, value in thresholds.items()):
        raise ValueError("Issued forecasts refer to different thresholds.")
    return archived, hashes, thresholds


def verify_event_samples(tile_data, tile_ids, event_ids, issued, maps, supports, thresholds):
    from predict import predict_maps

    selected = {"492", "1111010"}
    indexes = {tile_id: index for index, tile_id in enumerate(issued["tile_id"].astype(str))}
    counts = {}
    for tile, tile_id, event in zip(tile_data, tile_ids, event_ids, strict=True):
        if event not in selected:
            continue
        index = indexes[tile_id]
        assert issued["event"][index] == event
        actual = predict_maps(tile, ROOT / "best_model", "both")
        for label, arm in ARMS.items():
            score, mask, threshold = actual[label.replace("_", "-")]
            assert threshold == thresholds[arm]
            expected_score, expected_mask = expected_tile(maps[arm][index], supports[index], thresholds[arm])
            np.testing.assert_array_equal(score, expected_score, err_msg=f"{tile_id} {label} score")
            np.testing.assert_array_equal(mask, expected_mask, err_msg=f"{tile_id} {label} mask")
        counts[event] = counts.get(event, 0) + 1
    if set(counts) != selected:
        raise ValueError("Verification did not cover both held-out activations.")
    print(f"All {sum(counts.values())} France and Peru tiles matched for both modes.", flush=True)
    return counts


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-only", action="store_true", help="Retrieve and verify the two native radar pairs.")
    args = parser.parse_args()
    rasterio = raster_backend()
    archive, hashes, thresholds = source_contract()
    roster = {row["tile_id"]: row for row in read_json(DATA / "roster.json")["tiles"]}
    shards = {row["path"]: row for row in read_json(ROOT / "data/activation_inventory.json")["shards"]}
    with np.load(archive, allow_pickle=False) as source:
        tile_ids, event_ids = source["tile_id"].astype(str), source["event"].astype(str)
        tile_data = source["x"]
        tiles = {name: tile_data[np.flatnonzero(tile_ids == tile_id).item()] for name, tile_id in EXAMPLES.items()}
    NATIVE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {}
        for name, tile_id in EXAMPLES.items():
            row = roster[tile_id]
            pending[name] = pool.submit(prepare_native, rasterio, name, row, shards[row["shard"]], tiles[name])
        native = {name: worker.result() for name, worker in pending.items()}
    if args.fetch_only:
        return

    verified = {}
    with np.load(RESULTS / "fresh_forecasts.npz", allow_pickle=False) as issue:
        ids = issue["tile_id"].astype(str)
        maps = {arm: issue[arm] for arm in ARMS.values()}
        supports = issue["support"]
        with TemporaryDirectory(dir=HERE) as scratch:
            for name, tile_id in EXAMPLES.items():
                index = np.flatnonzero(ids == tile_id).item()
                expected = {label: expected_tile(maps[arm][index], supports[index], thresholds[arm])
                            for label, arm in ARMS.items()}
                check_prepared(tile_id, archive, Path(scratch), expected)
                native_paths, native_source = native[name]
                geotiff = check_geotiff(rasterio, native_paths, Path(scratch), name, expected)
                verified[name] = {
                    "tile_id": tile_id, "activation": roster[tile_id]["event"],
                    "prepared_archive_cli_exact": True, "native_geotiff_cli_exact": True,
                    "native_source": {key: native_source[key] for key in ("revision", "shard", "byte_range", "range_sha256", "input_sha256")},
                    "geotiff": geotiff,
                }
                print(f"{name}: both prepared and GeoTIFF CLI scores and masks exactly match the issue.", flush=True)
        event_counts = verify_event_samples(tile_data, tile_ids, event_ids, issue, maps, supports, thresholds)

    acquire.write_json(HERE / "verification.json", {
        "verified_utc": acquire.now(),
        "predictor_sha256": acquire.file_hash(ROOT / "predict.py"),
        "frozen_input_sha256": hashes, "thresholds": thresholds,
        "examples": verified,
        "prepared_tiles_verified_by_activation": event_counts,
    })


if __name__ == "__main__":
    main()

