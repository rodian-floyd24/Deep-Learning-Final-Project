"""Reproduce and verify the paired boosting and CNN demo GeoTIFFs."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from verify_demo import (
    EXAMPLES, HERE, NATIVE, RESULTS, ROOT, acquire, check_sha256, expected_tile,
    raster_backend, read_json, run_cli,
)

ARMS = ("spatial_paired", "cnn_paired")


def check_example(rasterio, name, tile_id, expected, thresholds, scratch):
    native_source = read_json(NATIVE/f"{name}_source.json")
    if native_source["metadata"]["tile_id"] != tile_id:
        raise ValueError(f"{name}: native file receipt identifies a different tile.")
    before = NATIVE/f"{name}_before_vv_vh.tif"
    after = NATIVE/f"{name}_after_vv_vh.tif"
    for scene in (before, after):
        check_sha256(scene, native_source["input_sha256"][scene.name])
    output = HERE/f"{name}_paired_comparison.tif"
    generated = output if output.exists() else scratch/output.name
    if not generated.exists():
        run_cli("--pre", before, "--post", after, "--recall-study", "paired-comparison",
                "--output", generated)

    max_differences = {}
    from affine import Affine
    with rasterio.open(generated) as actual, rasterio.open(after) as source:
        if (actual.count != 4 or actual.shape != (112, 112) or actual.crs != source.crs
                or actual.transform != source.transform * Affine.scale(2)
                or actual.bounds != source.bounds or actual.nodata != -9999):
            raise ValueError(f"{name}: output grid or nodata does not match the source.")
        for index, arm in enumerate(ARMS):
            score, mask = expected[arm]
            support = mask >= 0
            score_band, mask_band = index * 2 + 1, index * 2 + 2
            score_array = actual.read(score_band)
            np.testing.assert_array_equal(score_array[~support], -9999)
            np.testing.assert_array_equal(actual.read(mask_band), np.where(support, mask, -9999))
            # The issued score used a batch of eight tiles. Bound any float32
            # differences caused by single-tile convolution, while requiring exact masks.
            if arm == "cnn_paired":
                np.testing.assert_allclose(score_array[support], score[support], rtol=1e-6, atol=5e-7)
            else:
                np.testing.assert_array_equal(score_array[support], score[support])
            max_differences[arm] = float(np.abs(score_array[support] - score[support]).max())
            for band in (score_band, mask_band):
                tags = actual.tags(band)
                if tags["model"] != arm or float(tags["threshold"]) != thresholds[arm]:
                    raise ValueError(f"{name}: output band does not use the frozen model cutoff.")
    if generated != output:
        generated.replace(output)
    return {
        "tile_id": tile_id,
        "activation": native_source["metadata"]["event"],
        "output": output.name,
        "output_sha256": acquire.file_hash(output),
        "mask_matches": "exact on all cells including nodata",
        "maximum_absolute_score_difference": max_differences,
    }


def main():
    rasterio = raster_backend()
    issue = read_json(RESULTS/"fresh_issue.json")
    forecast_path = RESULTS/"fresh_forecasts.npz"
    freeze_path = ROOT/"recall/validation_freeze.json"
    forecast_hash = check_sha256(forecast_path, issue["forecast_sha256"])
    freeze_hash = check_sha256(freeze_path, issue["validation_freeze_sha256"])
    freeze = read_json(freeze_path)
    thresholds = {arm: freeze["arms"][arm]["threshold"] for arm in ARMS}
    if thresholds != {arm: issue["thresholds"][arm] for arm in ARMS}:
        raise ValueError("The issued forecasts use different validation cutoffs.")
    checkpoint = "cnn/paired/checkpoint.pt"
    checkpoint_hash = check_sha256(ROOT/checkpoint, freeze["model_sha256"][checkpoint])
    examples = {}
    with np.load(forecast_path, allow_pickle=False) as forecasts, TemporaryDirectory(dir=HERE) as tmp:
        ids = forecasts["tile_id"].astype(str)
        indices = {name: np.flatnonzero(ids == tile_id).item() for name, tile_id in EXAMPLES.items()}
        support = forecasts["support"]
        scores = {arm: forecasts[arm] for arm in ARMS}
        for name, tile_id in EXAMPLES.items():
            index = indices[name]
            expected = {arm: expected_tile(scores[arm][index], support[index], thresholds[arm])
                        for arm in ARMS}
            examples[name] = check_example(rasterio, name, tile_id, expected, thresholds, Path(tmp))
    path = HERE/"paired_comparison_verification.json"
    acquire.write_json(path, {
        "verified_utc": acquire.now(),
        "predictor_sha256": acquire.file_hash(ROOT/"predict.py"),
        "issued_forecast_sha256": forecast_hash,
        "validation_freeze_sha256": freeze_hash,
        "paired_cnn_checkpoint_sha256": checkpoint_hash,
        "thresholds": thresholds,
        "examples": examples,
    })
    print(path)


if __name__ == "__main__":
    main()
