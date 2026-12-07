"""Classical Sentinel-1 water-mapping baselines for the locked Sen1Floods11 split."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import uniform_filter
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DEFAULT_TILES = HERE / "data" / "tiles.npz"
DEFAULT_OUTPUT = HERE / "baselines"
SPLITS = {
    "train": {"India", "Paraguay", "Mekong", "Pakistan", "Somalia", "Nigeria"},
    "validation": {"Ghana", "Spain"},
    "test": {"USA", "Bolivia", "Sri-Lanka"},
}
FEATURE_WINDOWS = (3, 7, 15)
THRESHOLDS = np.arange(1, 20, dtype=np.float64) / 20
SAMPLES_PER_TILE = 2048
SEED = 2601
THREADS = 2


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, values):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load_tiles(path):
    with np.load(path, allow_pickle=False) as package:
        event = package["event"].astype(str)
        tile_id = package["tile_id"].astype(str)
        split = package["split"].astype(str)
        x = package["x"]
    if x.shape != (len(tile_id), 2, 128, 128) or len(set(tile_id)) != len(tile_id):
        raise ValueError("Expected distinct tile IDs and two 128×128 radar bands per tile.")
    if not (len(event) == len(split) == len(tile_id)) or set(split) != set(SPLITS):
        raise ValueError("Tile metadata are incomplete.")
    for partition, expected in SPLITS.items():
        if set(event[split == partition]) != expected:
            raise ValueError(f"Event membership differs from the protocol for {partition}.")
    return x, event, tile_id, split


def development_masks(path, label_path, row_indices, expected_ids):
    if label_path:
        with np.load(label_path, allow_pickle=False) as package:
            tile_id = package["tile_id"].astype(str)
            if len(tile_id) != len(expected_ids) or set(tile_id) != set(expected_ids):
                raise ValueError("The separate development labels must match only training and validation tiles.")
            locations = {name: i for i, name in enumerate(tile_id)}
            y = package["y"][[locations[name] for name in expected_ids]]
    else:
        with np.load(path, allow_pickle=False) as package:
            y = package["y"][row_indices]
    if y.shape != (len(expected_ids), 128, 128) or not np.isin(y, (-1, 0, 1)).all():
        raise ValueError("Development targets must use -1 ignored, 0 land, and 1 water.")
    return y


def feature_arrays(image):
    """Return raw band features, contextual features, and a radar support mask."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[0] != 2:
        raise ValueError("Expected one [2, height, width] image in VV, VH order.")
    valid = np.isfinite(image).all(axis=0)
    raw = np.moveaxis(image, 0, -1)
    vv, vh = image
    fields = [vv, vh, vv - vh]
    weight = valid.astype(np.float32)
    for window in FEATURE_WINDOWS:
        local_weight = uniform_filter(weight, size=window, mode="reflect")
        denominator = np.maximum(local_weight, np.finfo(np.float32).eps)
        for band in image:
            values = np.where(valid, band, 0)
            mean = uniform_filter(values, size=window, mode="reflect") / denominator
            squared_mean = uniform_filter(values * values, size=window, mode="reflect") / denominator
            fields.extend((mean, np.sqrt(np.maximum(squared_mean - mean * mean, 0))))
    spatial = np.stack(fields, axis=-1)
    return raw, spatial, valid


def otsu_vh(image, valid):
    """Classify the dark side of the tile-wise VH Otsu split as water."""
    values = np.asarray(image[1][valid], dtype=np.float64)
    mask = np.zeros(valid.shape, dtype=np.uint8)
    if not values.size or values.min() == values.max():
        return mask
    histogram, edges = np.histogram(values, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    n = histogram.sum()
    left_n = histogram.cumsum()[:-1]
    right_n = n - left_n
    left_sum = (histogram * centers).cumsum()[:-1]
    total_sum = (histogram * centers).sum()
    eligible = (left_n > 0) & (right_n > 0)
    variance = np.full(left_n.shape, -np.inf)
    variance[eligible] = (n * left_sum[eligible] - left_n[eligible] * total_sum) ** 2 / (
        left_n[eligible] * right_n[eligible]
    )
    cutoff = edges[variance.argmax() + 1]
    mask[valid] = values < cutoff
    return mask


def probabilities(image, models):
    raw, spatial, valid = feature_arrays(image)
    maps = {key: np.full(valid.shape, np.nan, dtype=np.float32) for key in ("logistic", "spatial_tree")}
    if valid.any():
        for name, features in (("logistic", raw), ("spatial_tree", spatial)):
            maps[name][valid] = models[name].predict_proba(features[valid])[:, 1]
    return maps, valid


def load_artifact(directory=DEFAULT_OUTPUT):
    """Load trusted local artifacts produced by the benchmark's train command."""
    directory = Path(directory)
    receipt = json.loads((directory / "freeze.json").read_text())
    bundle = directory / "models.joblib"
    if sha256(bundle) != receipt["models_sha256"]:
        raise ValueError("The baseline model archive differs from its freeze receipt.")
    return {"models": joblib.load(bundle), "thresholds": receipt["thresholds"]}


def predict_array(image, artifact):
    """Map one model-grid [VV,VH] image with NaN at missing radar pixels."""
    with threadpool_limits(limits=THREADS):
        maps, valid = probabilities(image, artifact["models"])
    result = {"otsu": otsu_vh(image, valid), "valid_input": valid}
    for name, prob in maps.items():
        result[name] = (prob >= artifact["thresholds"][name]).astype(np.uint8)
        result[name + "_probability"] = prob
    return result


def training_sample(x, y):
    rng = np.random.default_rng(SEED)
    raw_rows, spatial_rows, labels = [], [], []
    for image, mask in zip(x, y, strict=True):
        raw, spatial, valid = feature_arrays(image)
        population = np.flatnonzero((valid & (mask != -1)).ravel())
        if len(population) > SAMPLES_PER_TILE:
            population = rng.choice(population, SAMPLES_PER_TILE, replace=False)
        raw_rows.append(raw.reshape(-1, raw.shape[-1])[population])
        spatial_rows.append(spatial.reshape(-1, spatial.shape[-1])[population])
        labels.append(mask.ravel()[population])
    return np.concatenate(raw_rows), np.concatenate(spatial_rows), np.concatenate(labels)


def confusion_histogram(prob, truth, thresholds):
    n = len(thresholds) + 1
    bucket = np.searchsorted(thresholds.astype(prob.dtype), prob, side="right")
    tp = np.bincount(bucket[truth == 1], minlength=n)[::-1].cumsum()[::-1][1:]
    fp = np.bincount(bucket[truth == 0], minlength=n)[::-1].cumsum()[::-1][1:]
    return np.column_stack((tp, fp, int(np.count_nonzero(truth == 1)) - tp))


def select_thresholds(images, labels, events, models):
    # Compare using a pooled confusion matrix per validation event, giving each
    # validation event equal weight regardless of how many imagery tiles it has.
    totals = {
        model: {e: np.zeros((len(THRESHOLDS), 3), dtype=np.int64) for e in sorted(set(events))}
        for model in models
    }
    for image, label, event in zip(images, labels, events, strict=True):
        maps, valid = probabilities(image, models)
        valid &= label != -1
        for model, p in maps.items():
            totals[model][event] += confusion_histogram(p[valid], label[valid], THRESHOLDS)
    selected, curves = {}, {}
    for model, by_event in totals.items():
        event_iou = {}
        for event, matrix in by_event.items():
            union = matrix.sum(axis=1)
            event_iou[event] = np.divide(matrix[:, 0], union, out=np.ones(len(union)), where=union > 0)
        macro = np.mean(list(event_iou.values()), axis=0)
        best = min(
            range(len(THRESHOLDS)),
            key=lambda i: (-macro[i], abs(round(float(THRESHOLDS[i]) - 0.5, 8)), THRESHOLDS[i]),
        )
        selected[model] = float(THRESHOLDS[best])
        curves[model] = {
            "selected_event_macro_water_iou": float(macro[best]),
            "event_macro_water_iou": macro.tolist(),
            "water_iou_by_event": {event: scores.tolist() for event, scores in event_iou.items()},
        }
    return selected, curves


def train(path, output, label_path):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "freeze.json").exists():
        raise ValueError("A baseline freeze already exists. Use another output directory for a separate run.")
    x, event, tile_id, split = load_tiles(path)
    train_mask = split == "train"
    validation_mask = split == "validation"
    is_development = train_mask | validation_mask
    label = development_masks(path, label_path, np.flatnonzero(is_development), tile_id[is_development])
    development_split = split[is_development]
    with threadpool_limits(limits=THREADS):
        x_raw, x_spatial, target = training_sample(x[train_mask], label[development_split == "train"])
        if set(target) != {0, 1}:
            raise ValueError("The sampled training pixels must include land and water.")
        models = {
            "logistic": make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=200, C=1.0, random_state=SEED)
            ).fit(x_raw, target),
            "spatial_tree": HistGradientBoostingClassifier(
                max_iter=100, max_leaf_nodes=31, max_bins=63, learning_rate=0.1,
                l2_regularization=1.0, min_samples_leaf=40, early_stopping=False, random_state=SEED,
            ).fit(x_spatial, target),
        }
        print(f"Fit both baselines on {len(target):,} sampled pixels.", flush=True)
        selected, curves = select_thresholds(
            x[validation_mask], label[development_split == "validation"], event[validation_mask], models,
        )
    bundle = output / "models.joblib"
    temp = bundle.with_suffix(".partial")
    joblib.dump(models, temp, compress=3)
    temp.replace(bundle)
    write_json(output / "freeze.json", {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_thresholds": THRESHOLDS.tolist(),
        "thresholds": selected,
        "validation": curves,
        "validation_metric": "Mean of event-level pooled water IoU; ties closest to 0.50 then lower.",
        "training_pixels": len(target),
        "sampled_water_pixels": int(target.sum()),
        "training_tiles": int(train_mask.sum()),
        "validation_tiles": int(validation_mask.sum()),
        "features": {"logistic": ["VV", "VH"], "spatial_tree": "VV, VH, VV-VH, and local means and standard deviations for both bands"},
        "context_windows_model_pixels": list(FEATURE_WINDOWS),
        "max_sampled_pixels_per_tile": SAMPLES_PER_TILE,
        "otsu": "Unsupervised tile-wise 256-bin VH Otsu threshold; dark side is water; a constant tile yields land.",
        "hyperparameters": {
            "logistic": models["logistic"][-1].get_params(),
            "spatial_tree": models["spatial_tree"].get_params(),
        },
        "data_sha256": sha256(path),
        "development_labels_sha256": None if not label_path else sha256(label_path),
        "test_labels_used": False,
        "separate_development_archive": bool(label_path),
        "models_sha256": sha256(bundle),
        "script_sha256": sha256(Path(__file__)),
        "sklearn_version": sklearn.__version__,
    })
    print("Frozen validation thresholds:", selected, flush=True)


def issue(path, output):
    artifact = load_artifact(output)
    freeze = json.loads((output / "freeze.json").read_text())
    if freeze["data_sha256"] != sha256(path):
        raise ValueError("The tile archive differs from the model freeze.")
    x, event, tile_id, split = load_tiles(path)
    on_test = split == "test"
    with threadpool_limits(limits=THREADS):
        predicted = [predict_array(image, artifact) for image in x[on_test]]
    stacked = {name: np.stack([tile[name] for tile in predicted]) for name in predicted[0]}
    destination = output / "test_predictions.npz"
    temp = destination.with_suffix(".partial")
    with temp.open("wb") as out:
        np.savez_compressed(out, tile_id=tile_id[on_test], event=event[on_test], **stacked)
    temp.replace(destination)
    write_json(output / "issue.json", {
        "issued_utc": datetime.now(timezone.utc).isoformat(),
        "tiles": int(on_test.sum()),
        "test_events": sorted(set(event[on_test])),
        "test_labels_opened": False,
        "predictions_sha256": sha256(destination),
        "freeze_sha256": sha256(output / "freeze.json"),
    })
    print(f"Issued {len(predicted)} test tile rasters.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "issue", "all"))
    parser.add_argument("--tiles", type=Path, default=DEFAULT_TILES)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    labels = args.labels or args.tiles.with_name("train_validation_labels.npz")
    if args.command != "issue":
        if args.labels is not None and not labels.is_file():
            parser.error("The requested development label file does not exist.")
        train(args.tiles, args.output, labels if labels.is_file() else None)
    if args.command != "train":
        issue(args.tiles, args.output)


if __name__ == "__main__":
    main()
