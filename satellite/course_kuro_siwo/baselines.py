"""Fit and issue four matched conventional Kuro Siwo flood segmentation baselines."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import joblib
from lightgbm import LGBMClassifier, __version__ as lightgbm_version
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "tiles.npz"
DEFAULT_ARTIFACT = HERE / "baselines"
MODES = ("post", "paired")
ARMS = ("logistic_post", "logistic_paired", "spatial_post", "spatial_paired")
THRESHOLDS = np.arange(1, 20, dtype=np.float32) / 20
WINDOWS = (3, 7, 15)
MAX_PIXELS_PER_TILE = 768
MAX_TOTAL_PIXELS = 350_000
SEED = 2601
THREADS = 2
SPATIAL_PARAMETERS = {
    "n_estimators": 100,
    "num_leaves": 31,
    "learning_rate": 0.08,
    "max_bin": 63,
    "min_child_samples": 40,
    "reg_lambda": 1.0,
    "n_jobs": THREADS,
    "random_state": SEED,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, payload):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_tiles(path, development=False):
    with np.load(path, allow_pickle=False) as package:
        x = package["x"]
        event = package["event"].astype(str)
        tile_id = package["tile_id"].astype(str)
        split = package["split"].astype(str)
        y = package["y"] if development else None
    if x.ndim != 4 or x.shape[1] != 4 or len(tile_id) != len(x):
        raise ValueError("Expected tiles with pre VV, pre VH, post VV and post VH.")
    if not (len(split) == len(event) == len(x)) or len(np.unique(tile_id)) != len(x):
        raise ValueError("Tile metadata contain missing or duplicate entries.")
    if set(split) != {"train", "validation", "test"}:
        raise ValueError("The three partitions must be nonempty.")
    for storm in np.unique(event):
        if len(np.unique(split[event == storm])) != 1:
            raise ValueError(f"Flood event occurs in multiple partitions: {storm}")
    if development:
        if y.shape != (len(x), *x.shape[-2:]) or not np.isin(y, (-1, 0, 1, 2)).all():
            raise ValueError("Expected native land, permanent water, and flood classes.")
        if (y[split == "test"] != -1).any():
            raise ValueError("The working file must contain only placeholders for test labels.")
    return x, y, event, tile_id, split


def features(image, mode, spatial=False):
    """Generate features using only the channels available to the selected arm."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[0] not in (2, 4):
        raise ValueError("Supply post VV/VH or aligned pre VV/VH and post VV/VH.")
    if mode == "paired" and image.shape[0] != 4:
        raise ValueError("Paired models require four channels.")
    bands = image[-2:] if mode == "post" else image
    valid = np.isfinite(bands).all(axis=0)
    if not spatial:
        return np.moveaxis(bands, 0, -1), valid
    fields = [*bands, bands[-2] - bands[-1]]
    context = list(bands)
    if mode == "paired":
        changes = bands[2:] - bands[:2]
        fields.extend((bands[0] - bands[1], *changes))
        context.extend(changes)
    weight = valid.astype(np.float32)
    for window in WINDOWS:
        local_weight = uniform_filter(weight, size=window, mode="reflect")
        denominator = np.maximum(local_weight, np.finfo(np.float32).eps)
        for band in context:
            observed = np.where(valid, band, 0)
            mean = uniform_filter(observed, size=window, mode="reflect") / denominator
            second = uniform_filter(observed * observed, size=window, mode="reflect") / denominator
            fields.extend((mean, np.sqrt(np.maximum(second - mean * mean, 0))))
    return np.stack(fields, axis=-1), valid


def sample_training(images, labels):
    rng = np.random.default_rng(SEED)
    selected = []
    target = []
    # The identical spatial sample is used for all four models. A per-tile cap
    # bounds compute while retaining training coverage across complete events.
    budget = min(MAX_PIXELS_PER_TILE, max(1, MAX_TOTAL_PIXELS // len(images)))
    for image, label in zip(images, labels, strict=True):
        population = np.flatnonzero((np.isfinite(image).all(axis=0) & (label != -1)).ravel())
        if len(population) > budget:
            population = rng.choice(population, budget, replace=False)
        selected.append(population)
        target.append(label.ravel()[population])
    y = np.concatenate(target)
    if not (np.any(y == 2) and np.any(y < 2)):
        raise ValueError("The sampled labels must contain flood and non-flood pixels.")
    return selected, y


def model_scores(model, family, rows):
    if family == "spatial":
        return model.booster_.predict(rows, num_threads=THREADS).astype(np.float32)
    return model.predict_proba(rows)[:, 1].astype(np.float32)


def probability_map(image, arm, model):
    family, mode = arm.split("_")
    rows, valid = features(image, mode, spatial=family == "spatial")
    forecast = np.full(valid.shape, np.nan, dtype=np.float32)
    if np.any(valid):
        forecast[valid] = model_scores(model, family, rows[valid])
    return forecast, valid


def threshold_counts(score, labels):
    """Count binomial confusion terms on all candidate thresholds at once."""
    bins = np.searchsorted(THRESHOLDS, score, side="right")
    size = len(THRESHOLDS) + 1
    flood = labels == 2
    permanent = labels == 1
    terms = []
    for subset in (flood, ~flood, permanent):
        terms.append(np.bincount(bins[subset], minlength=size)[::-1].cumsum()[::-1][1:])
    tp, fp, permanent_fp = terms
    return np.column_stack((tp, fp, int(flood.sum()) - tp, permanent_fp))


def best_threshold(model, arm, images, labels, events):
    levels = {
        name: np.zeros((len(THRESHOLDS), 4), dtype=np.int64)
        for name in sorted(set(events))
    }
    counts = {name: 0 for name in levels}
    permanent = {name: 0 for name in levels}
    for image, label, name in zip(images, labels, events, strict=True):
        support = np.isfinite(image).all(axis=0) & (label != -1)
        if not np.any(support):
            continue
        probability, _ = probability_map(image, arm, model)
        levels[name] += threshold_counts(probability[support], label[support])
        counts[name] += int(support.sum())
        permanent[name] += int((support & (label == 1)).sum())
    usable_events = [name for name in levels if counts[name] > 0]
    if not usable_events:
        raise ValueError("The validation split has no valid labeled pixels.")
    positive_events = [name for name in usable_events if levels[name][0, [0, 2]].sum() > 0]
    if not positive_events:
        raise ValueError("Validation needs at least one event with a reference flood pixel.")
    curve = {}
    for name in positive_events:
        terms = levels[name]
        union = terms[:, :3].sum(axis=1)
        curve[name] = np.divide(terms[:, 0], union, out=np.ones(len(union)), where=union > 0)
    macro = np.mean(list(curve.values()), axis=0)
    best = min(
        range(len(THRESHOLDS)),
        key=lambda i: (-macro[i], abs(round(float(THRESHOLDS[i]) - 0.5, 6)), THRESHOLDS[i]),
    )
    return float(round(float(THRESHOLDS[best]), 2)), {
        "chosen_macro_flood_iou": float(macro[best]),
        "macro_flood_iou": macro.tolist(),
        "chosen_flood_iou_by_event": {name: float(values[best]) for name, values in curve.items()},
        "validation_events_with_reference_flood": positive_events,
        "chosen_background_only_false_flood_by_event": {
            name: [int(levels[name][best, 1]), counts[name]]
            for name in usable_events if name not in positive_events
        },
        "chosen_permanent_water_false_flood_by_event": {
            name: [int(levels[name][best, 3]), permanent[name]] for name in usable_events
        },
    }


def train(path, output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "freeze.json").exists():
        raise ValueError("A frozen run already exists in this directory.")
    x, y, event, _, split = load_tiles(path, development=True)
    train_mask = split == "train"
    validation_mask = split == "validation"
    train_images, validation_images = x[train_mask], x[validation_mask]
    coordinates, multiclass = sample_training(train_images, y[train_mask])
    target = multiclass == 2
    print(
        f"Common fitting sample: {len(target):,} pixels, "
        f"{target.sum():,} newly flooded, {(multiclass == 1).sum():,} permanent water.",
        flush=True,
    )
    models, thresholds, validation = {}, {}, {}
    with threadpool_limits(limits=THREADS):
        for arm in ARMS:
            family, mode = arm.split("_")
            sample = []
            for image, take in zip(train_images, coordinates, strict=True):
                plane, _ = features(image, mode, spatial=family == "spatial")
                sample.append(plane.reshape(-1, plane.shape[-1])[take])
            design = np.concatenate(sample)
            if family == "spatial":
                model = LGBMClassifier(**SPATIAL_PARAMETERS)
            else:
                model = make_pipeline(
                    StandardScaler(), LogisticRegression(max_iter=150, C=1.0, random_state=SEED)
                )
            model.fit(design, target)
            del design, sample
            models[arm] = model
            thresholds[arm], validation[arm] = best_threshold(
                model, arm, validation_images, y[validation_mask], event[validation_mask]
            )
            print(
                f"{arm}: threshold {thresholds[arm]:.2f}, "
                f"validation event-macro flood IoU {validation[arm]['chosen_macro_flood_iou']:.4f}",
                flush=True,
            )
    bundle = output / "models.joblib"
    temporary = bundle.with_suffix(".partial")
    joblib.dump(models, temporary, compress=3)
    temporary.replace(bundle)
    write_json(output / "freeze.json", {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "arms": list(ARMS),
        "thresholds": thresholds,
        "threshold_grid": [round(float(value), 2) for value in THRESHOLDS],
        "threshold_metric": "Mean of pooled flood IoU across validation events with a reference flood pixel. Ties use closest to 0.50, then lower.",
        "validation_reference_positive_only": True,
        "validation": validation,
        "training_tiles": int(train_mask.sum()),
        "training_pixels": len(target),
        "sampled_flood_pixels": int(target.sum()),
        "sampled_permanent_water_pixels": int((multiclass == 1).sum()),
        "validation_tiles": int(validation_mask.sum()),
        "sampling": {"per_tile_cap": MAX_PIXELS_PER_TILE, "total_budget": MAX_TOTAL_PIXELS, "seed": SEED},
        "positive_label": 2,
        "negative_labels": [0, 1],
        "raw_features": {
            "post": ["post_vv", "post_vh"],
            "paired": ["pre_vv", "pre_vh", "post_vv", "post_vh"],
        },
        "context_features": "Band-wise local means/stds, same-date VV−VH, and signed post−pre with local means/stds for the paired arm.",
        "context_windows": list(WINDOWS),
        "spatial_parameters": SPATIAL_PARAMETERS,
        "logistic_parameters": {"max_iter": 150, "C": 1.0, "train_standardization": True},
        "models_sha256": sha256(bundle),
        "data_sha256": sha256(path),
        "script_sha256": sha256(Path(__file__)),
        "sklearn_version": sklearn_version,
        "lightgbm_version": lightgbm_version,
        "test_labels_used": False,
    })


def load_artifact(directory=DEFAULT_ARTIFACT):
    """Load trusted local joblib objects after checking the freeze receipt."""
    directory = Path(directory)
    freeze = json.loads((directory / "freeze.json").read_text())
    bundle = directory / "models.joblib"
    if freeze["models_sha256"] != sha256(bundle):
        raise ValueError("Conventional model bytes differ from the freeze.")
    return {"models": joblib.load(bundle), "thresholds": freeze["thresholds"]}


def predict_array(image, artifact, arm):
    """Return score, binary flood mask and valid support for one model and tile."""
    if arm not in ARMS:
        raise ValueError(f"Unknown conventional model: {arm}")
    with threadpool_limits(limits=THREADS):
        scores, valid = probability_map(image, arm, artifact["models"][arm])
    return {
        "score": scores,
        "mask": (scores >= np.float32(artifact["thresholds"][arm])).astype(np.uint8),
        "valid": valid,
    }


def issue(path, output):
    artifact = load_artifact(output)
    freeze_path = output / "freeze.json"
    freeze = json.loads(freeze_path.read_text())
    if freeze["data_sha256"] != sha256(path):
        raise ValueError("The issue input differs from the model freeze.")
    x, _, event, tile_id, split = load_tiles(path)
    test = split == "test"
    test_images = x[test]
    shape = (len(test_images), *test_images.shape[-2:])
    payload = {"tile_id": tile_id[test], "event": event[test]}
    with threadpool_limits(limits=THREADS):
        for arm in ARMS:
            scores = np.empty(shape, dtype=np.float32)
            for index, image in enumerate(test_images):
                scores[index], _ = probability_map(image, arm, artifact["models"][arm])
            payload[arm] = (scores >= np.float32(artifact["thresholds"][arm])).astype(np.uint8)
            payload[f"{arm}_score"] = np.nan_to_num(scores, nan=0.0, copy=False)
    final = output / "test_predictions.npz"
    temporary = final.with_suffix(".partial")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary.replace(final)
    write_json(output / "issue.json", {
        "issued_utc": datetime.now(timezone.utc).isoformat(),
        "tiles": len(test_images),
        "test_events": sorted(set(event[test])),
        "test_labels_opened": False,
        "unsupported_score_value": 0.0,
        "predictions_sha256": sha256(final),
        "freeze_sha256": sha256(freeze_path),
    })
    print(f"Frozen forecasts for {len(test_images)} test tiles.", flush=True)


def reselect(path, output):
    """Apply the reference-positive validation rule to existing fitted models."""
    freeze_path = output / "freeze.json"
    issue_path = output / "issue.json"
    old_freeze = json.loads(freeze_path.read_text())
    if old_freeze.get("validation_reference_positive_only"):
        raise ValueError("This run already uses reference-positive validation events.")
    old_issue = json.loads(issue_path.read_text())
    forecast_path = output / "test_predictions.npz"
    if (old_freeze["data_sha256"] != sha256(path)
            or old_issue["freeze_sha256"] != sha256(freeze_path)
            or old_issue["predictions_sha256"] != sha256(forecast_path)):
        raise ValueError("The fitted model or issued forecast does not match its receipt.")
    artifact = load_artifact(output)
    x, y, event, _, split = load_tiles(path, development=True)
    is_validation = split == "validation"
    thresholds, selected = {}, {}
    with threadpool_limits(limits=THREADS):
        for arm in ARMS:
            thresholds[arm], selected[arm] = best_threshold(
                artifact["models"][arm], arm, x[is_validation], y[is_validation], event[is_validation]
            )
            print(f"{arm}: threshold {thresholds[arm]:.2f}; validation event-macro flood IoU "
                  f"{selected[arm]['chosen_macro_flood_iou']:.4f}", flush=True)
    with np.load(forecast_path, allow_pickle=False) as previous:
        payload = {name: previous[name] for name in previous.files}
    for arm in ARMS:
        payload[arm] = (payload[f"{arm}_score"] >= np.float32(thresholds[arm])).astype(np.uint8)
    pending = forecast_path.with_suffix(".partial")
    with pending.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    shutil.copy2(freeze_path, output / "initial_freeze.json")
    shutil.copy2(issue_path, output / "initial_issue.json")
    old_freeze.update({
        "thresholds": thresholds,
        "validation": selected,
        "threshold_metric": "Mean of pooled flood IoU across validation events with a reference flood pixel. Ties use closest to 0.50, then lower.",
        "validation_reference_positive_only": True,
        "thresholds_reselected_utc": datetime.now(timezone.utc).isoformat(),
        "selection_script_sha256": sha256(Path(__file__)),
        "fit_unchanged": True,
    })
    write_json(freeze_path, old_freeze)
    pending.replace(forecast_path)
    old_issue.update({
        "issued_utc": datetime.now(timezone.utc).isoformat(),
        "predictions_sha256": sha256(forecast_path),
        "freeze_sha256": sha256(freeze_path),
        "unchanged_scores_rethresholded": True,
    })
    write_json(issue_path, old_issue)
    print("Reselected on reference-positive validation events without refitting or opening test labels.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "issue", "all", "reselect"))
    parser.add_argument("--tiles", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_ARTIFACT)
    args = parser.parse_args()
    if args.phase in ("train", "all"):
        train(args.tiles, args.output)
    if args.phase in ("issue", "all"):
        issue(args.tiles, args.output)
    if args.phase == "reselect":
        reselect(args.tiles, args.output)


if __name__ == "__main__":
    main()
