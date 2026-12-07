"""Acquire and verify the publisher's 446 Sen1Floods11 v1.1 hand-labeled pairs."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

from sar_raster import BLOCK_SIZE, MIN_VALID_PIXELS, pool_radar, pool_water

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OBJECTS = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o"
PREFIX = "v1.1/data/flood_events/HandLabeled"
LAYERS = ("S1Hand", "LabelHand")
CONNECTION = threading.local()


def fetch(url, *, params=None):
    if not hasattr(CONNECTION, "session"):
        CONNECTION.session = requests.Session()
    for attempt in range(4):
        try:
            response = CONNECTION.session.get(url, params=params, timeout=(15, 90))
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Download retry loop exhausted.")


def list_layer(layer):
    params = {"prefix": f"{PREFIX}/{layer}/", "maxResults": 1000}
    objects = {}
    while True:
        answer = fetch(OBJECTS, params=params).json()
        for obj in answer.get("items", []):
            name = Path(obj["name"]).name
            suffix = f"_{layer}.tif"
            if name.endswith(suffix):
                objects[name.removesuffix(suffix)] = obj
        cursor = answer.get("nextPageToken")
        if not cursor:
            return objects
        params["pageToken"] = cursor


def verified_bytes(data, obj):
    md5 = base64.b64encode(hashlib.md5(data, usedforsecurity=False).digest()).decode("ascii")
    return len(data) == int(obj["size"]) and md5 == obj["md5Hash"]


def acquire_object(obj):
    rel = Path(obj["name"])
    destination = DATA / "raw" / rel.parent.name / rel.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = destination.read_bytes() if destination.exists() else b""
    if not verified_bytes(data, obj):
        data = fetch(obj["mediaLink"]).content
        if not verified_bytes(data, obj):
            raise RuntimeError(f"Publisher size or MD5 differs for {obj['name']}.")
        partial = destination.with_suffix(".partial")
        partial.write_bytes(data)
        os.replace(partial, destination)
    return {
        "local_path": destination.relative_to(HERE).as_posix(),
        "source_url": obj["mediaLink"],
        "generation": obj["generation"],
        "bytes": int(obj["size"]),
        "md5_base64": obj["md5Hash"],
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def raster_pair(image_path, label_path):
    import rasterio

    with rasterio.open(image_path) as image, rasterio.open(label_path) as label:
        if image.shape != (512, 512) or image.count != 2 or label.shape != image.shape or label.count != 1:
            raise ValueError(f"Unexpected shape or band count for {image_path.name}.")
        if image.crs != label.crs or not image.transform.almost_equals(label.transform, precision=1e-9):
            raise ValueError(f"Unaligned source grids for {image_path.name}.")
        native = image.read(masked=True, out_dtype="float32").filled(np.nan)
        labels = label.read(1, masked=True).filled(-1)
        transform = image.transform.to_gdal()
        epsg = str(image.crs)
    pooled, available = pool_radar(native)
    return pooled, pool_water(labels, available), transform, epsg


def save_npz(path, **arrays):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as file:
        np.savez_compressed(file, **arrays)
    os.replace(temporary, path)


def file_sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--workers", type=int, default=12)
    options = args.parse_args()
    protocol_path = DATA / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    groups = {event: group for group, events in protocol["events"].items() for event in events}
    layers = {layer: list_layer(layer) for layer in LAYERS}
    names = sorted(layers["S1Hand"])
    if len(names) != 446 or set(names) != layers["LabelHand"].keys():
        raise RuntimeError("Official hand-labeled radar and mask inventories must match exactly.")
    events = [name.rsplit("_", 1)[0] for name in names]
    splits = [groups[name] for name in events]
    if {split: splits.count(split) for split in groups.values()} != protocol["tile_counts"]:
        raise RuntimeError("Publisher event counts differ from the frozen protocol.")
    print("Verified metadata-only inventory of 446 pairs.", flush=True)

    def acquire_pair(name):
        return [acquire_object(layers[layer][name]) for layer in LAYERS]

    records = []
    height = 512 // BLOCK_SIZE
    x = np.empty((len(names), 2, height, height), dtype=np.float32)
    y = np.full((len(names), height, height), -1, dtype=np.int8)
    test = np.asarray(splits) == "test"
    test_y = np.empty((sum(test), height, height), dtype=np.int8)
    test_index = 0
    with ThreadPoolExecutor(max_workers=options.workers) as pool:
        for i, objects in enumerate(pool.map(acquire_pair, names)):
            image, label = (HERE / obj["local_path"] for obj in objects)
            x[i], reduced, transform, crs = raster_pair(image, label)
            if test[i]:
                test_y[test_index] = reduced
                test_index += 1
            else:
                y[i] = reduced
            records.append({
                "tile_id": names[i], "event": events[i], "split": splits[i],
                "radar": objects[0], "label": objects[1], "native_gdal_transform": transform, "crs": crs,
            })
            if (i + 1) % 25 == 0 or i + 1 == len(names):
                print(f"Verified and packed {i + 1}/{len(names)} radar/label pairs.", flush=True)

    train_path = DATA / "tiles.npz"
    holdout_path = DATA / "test_labels.npz"
    save_npz(train_path, x=x, y=y, tile_id=np.asarray(names), event=np.asarray(events), split=np.asarray(splits))
    save_npz(holdout_path, y=test_y, tile_id=np.asarray(names)[test])
    receipt = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "source": protocol["source"],
        "dataset_metadata": OBJECTS,
        "protocol_sha256": file_sha(protocol_path),
        "files": {path.name: file_sha(path) for path in (train_path, holdout_path)},
        "source_bytes": sum(obj["bytes"] for row in records for obj in (row["radar"], row["label"])),
        "tile_counts": protocol["tile_counts"],
        "source_pairs": records,
        "pooling": {
            "block_size": BLOCK_SIZE,
            "minimum_support": MIN_VALID_PIXELS,
            "radar": "Arithmetic mean of publisher dB per band, with shared finite, unmasked radar support.",
            "label": "Strict majority of observed water/land on radar-supported pixels; ties and sparse support ignored.",
        },
    }
    (DATA / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    with (DATA / "index.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["tile_id", "event", "split", "radar", "label", "crs"])
        for row in records:
            writer.writerow([row["tile_id"], row["event"], row["split"], row["radar"]["local_path"], row["label"]["local_path"], row["crs"]])
    print(f"Built {train_path} and sequestered test labels.", flush=True)


if __name__ == "__main__":
    main()
