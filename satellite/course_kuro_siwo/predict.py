"""Map newly flooded pixels with the saved Kuro Siwo models."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
PAIRED_CNN = "cnn_paired"
RECALL_ARMS = {
    "after-only": "spatial_post",
    "before-and-after": "spatial_paired",
    "paired-cnn": PAIRED_CNN,
}
RECALL_GROUPS = {
    "both": ("after-only", "before-and-after"),
    "paired-comparison": ("before-and-after", "paired-cnn"),
}
PAIRED_CHECKPOINT = "cnn/paired/checkpoint.pt"


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def select_tile(path, tile_id):
    """Read a prepared [pre VV, pre VH, post VV, post VH] model-input tile."""
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    with np.load(path, allow_pickle=False) as archive:
        data = archive["x"]
        if data.ndim == 3:
            return data
        if not tile_id:
            raise ValueError("Use --tile-id to select a tile from a multi-tile archive.")
        matches = np.flatnonzero(archive["tile_id"].astype(str) == tile_id)
        if len(matches) != 1:
            raise ValueError("Tile ID must match exactly one archive record.")
        return data[matches.item()]


def manifest_for(directory):
    manifest = json.loads((directory/"manifest.json").read_text())
    for name, digest in manifest["artifact_sha256"].items():
        if hash_file(directory/name) != digest:
            raise ValueError(f"Saved model fingerprint differs: {name}.")
    return manifest


def radar_support(tile, shape, allow_after_only):
    radar = np.asarray(tile, dtype=np.float32)
    valid_shapes = {shape, (2,*shape[1:])} if allow_after_only else {shape}
    if radar.shape not in valid_shapes:
        raise ValueError(f"Expected a radar array shaped {sorted(valid_shapes)} in the documented channel order and units.")
    support = np.isfinite(radar).all(axis=0)
    if not support.any():
        raise ValueError("No valid radar on this tile.")
    return radar, support


def apply_cutoff(score, support, cutoff):
    score = np.asarray(score, dtype=np.float32)
    if score.shape != support.shape or not np.isfinite(score[support]).all():
        raise ValueError("The supplied model returned invalid flood scores.")
    mask = np.where(support, score >= np.float32(cutoff), -1).astype(np.int8)
    return np.where(support, score, np.nan), mask


def saved_prediction(tile, directory, manifest):
    model_name, mode = manifest["arm"].split("_", 1)
    radar, support = radar_support(tile, tuple(manifest["input_shape"]), mode == "post")
    if model_name == "cnn":
        import torch
        from cnn import load_checkpoint, predict_array
        torch.set_num_threads(2)
        model, metadata = load_checkpoint(directory/manifest["checkpoint"])
        score = predict_array(radar, model, metadata)
    else:
        from baselines import load_artifact, predict_array
        artifact = load_artifact(directory)
        score = predict_array(radar, artifact, manifest["arm"])["score"]
    return apply_cutoff(score, support, manifest["threshold"])


def prediction(tile, directory):
    """Return scores and a mask at the original saved model's operating point."""
    return saved_prediction(tile, directory, manifest_for(directory))


def recall_cutoffs(directory, arms=("spatial_post", "spatial_paired")):
    """Load cutoffs and model artifacts matched to the issue receipt."""
    freeze_path = ROOT/"recall/validation_freeze.json"
    issue = json.loads((ROOT/"recall/results/fresh_issue.json").read_text())
    if hash_file(freeze_path) != issue["validation_freeze_sha256"]:
        raise ValueError("Recall study cutoffs differ from the issue receipt.")
    freeze = json.loads(freeze_path.read_text())
    if any(arm != PAIRED_CNN for arm in arms):
        for name in ("freeze.json", "models.joblib"):
            if hash_file(directory/name) != freeze["model_sha256"][f"baselines/{name}"]:
                raise ValueError(f"Recall study model fingerprint differs: {name}.")
    if PAIRED_CNN in arms:
        if hash_file(ROOT/PAIRED_CHECKPOINT) != freeze["model_sha256"][PAIRED_CHECKPOINT]:
            raise ValueError("Recall study paired CNN checkpoint fingerprint differs.")
    cutoffs = {}
    for arm in arms:
        cutoff = freeze["arms"][arm]["threshold"]
        if not 0 <= cutoff <= 1 or cutoff != issue["thresholds"][arm]:
            raise ValueError(f"Invalid issued cutoff for {arm}.")
        cutoffs[arm] = cutoff
    return cutoffs


def paired_cnn_score(radar):
    """Reuse the study inference worker without mixing LightGBM and Torch."""
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        np.save(directory/"radar.npy", radar)
        result = subprocess.run(
            [sys.executable, str(ROOT/"recall/cnn_inference.py"), scratch, "--mode", "paired"],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            detail = result.stderr.strip() or f"exit status {result.returncode}"
            raise ValueError(f"Paired CNN inference failed: {detail}")
        return np.load(directory/"cnn_paired.npy", allow_pickle=False)


def predict_maps(tile, directory, recall_study=None):
    """Return each requested mode's score, flood mask and cutoff on one grid."""
    if recall_study is None:
        manifest = manifest_for(directory)
        score, mask = saved_prediction(tile, directory, manifest)
        return {manifest["arm"]: (score, mask, manifest["threshold"])}

    # A four-band input keeps the same common support for both competing arms.
    radar, support = radar_support(tile, (4,112,112), recall_study == "after-only")
    modes = RECALL_GROUPS.get(recall_study, (recall_study,))
    arms = {mode: RECALL_ARMS[mode] for mode in modes}
    cutoffs = recall_cutoffs(directory, tuple(arms.values()))
    if any(arm != PAIRED_CNN for arm in arms.values()):
        from baselines import load_artifact, predict_array
        artifact = load_artifact(directory)
    results = {}
    for mode, arm in arms.items():
        scores = paired_cnn_score(radar) if arm == PAIRED_CNN else predict_array(radar, artifact, arm)["score"]
        score, mask = apply_cutoff(scores, support, cutoffs[arm])
        results[mode] = (score, mask, cutoffs[arm])
    return results


def geotiff(post_path, before_path, output, directory, recall_study=None):
    try:
        import rasterio
    except ModuleNotFoundError as error:
        if error.name != "rasterio":
            raise
        sys.path.insert(0, str(ROOT.parent/"course_flood_mapping/.deps"))
        try:
            import rasterio
        except ModuleNotFoundError as unavailable:
            raise ValueError("GeoTIFF inference requires rasterio.") from unavailable
    from affine import Affine
    from acquire import pool_radar

    with rasterio.open(post_path) as after:
        if after.count != 2 or after.shape != (224,224) or after.crs is None:
            raise ValueError("The after scene must be a 224×224 georeferenced tile with VV and VH bands.")
        if not after.transform or after.transform.is_identity:
            raise ValueError("The after scene is missing its georeferencing transform.")
        power = after.read(masked=True, out_dtype="float32").filled(np.nan)
        crs, transform = after.crs, after.transform
    if before_path:
        with rasterio.open(before_path) as before:
            if before.count != 2 or before.shape != power.shape[1:] or before.crs != crs or before.transform != transform:
                raise ValueError("Before and after VV/VH grids must match.")
            previous = before.read(masked=True, out_dtype="float32").filled(np.nan)
        power = np.concatenate((previous,power))
    radar, _ = pool_radar(power)
    results = predict_maps(radar, directory, recall_study)
    height, width = radar.shape[1:]
    transform = transform*Affine.scale(power.shape[2]/width,power.shape[1]/height)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        temp = Path(scratch)/"prediction.tif"
        with rasterio.open(temp,"w",driver="GTiff",width=width,height=height,count=2*len(results),
                           dtype="float32",crs=crs,transform=transform,nodata=-9999,compress="deflate") as dst:
            for index, (mode, (score, mask, cutoff)) in enumerate(results.items()):
                support = mask >= 0
                first_band = 2*index+1
                description = f"{mode.capitalize()} radar: " if len(results) > 1 else ""
                if recall_study == "paired-comparison":
                    name = "Paired CNN" if mode == "paired-cnn" else "Paired spatial boosting"
                    description = f"{name}: "
                dst.write(np.where(support,score,-9999).astype("float32"),first_band)
                dst.write(np.where(support,mask,-9999).astype("float32"),first_band+1)
                dst.set_band_description(first_band, description+"New-flood model score")
                dst.set_band_description(first_band+1, description+"New flood (1) or background (0)")
                if recall_study:
                    for band in (first_band, first_band+1):
                        dst.update_tags(band, model=RECALL_ARMS[mode], threshold=str(cutoff))
            dst.update_tags(
                model=",".join(RECALL_ARMS.get(mode, mode) for mode in results),
                source_power="linear VV,VH",
            )
        temp.replace(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT/"best_model")
    parser.add_argument(
        "--recall-study", choices=(*RECALL_ARMS, *RECALL_GROUPS),
        help="Use the frozen 80%% validation-recall cutoffs. 'both' compares the two boosting inputs, "
             "and 'paired-comparison' compares paired boosting with paired CNN.",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="Kuro Siwo radar .npy tile or .npz archive")
    inputs.add_argument("--post", type=Path, help="After-event two-band linear-power VV/VH GeoTIFF")
    parser.add_argument("--pre", type=Path, help="Matching before-event two-band linear-power VV/VH GeoTIFF")
    parser.add_argument("--linear-power", action="store_true", help="Apply native radar preprocessing to --input")
    parser.add_argument("--tile-id", help="Record ID when using a multi-tile archive")
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Write scores and flood masks to a new .npz or GeoTIFF.",
    )
    args = parser.parse_args()
    suffixes = {".tif", ".tiff"} if args.post else {".npz"}
    if args.output.suffix.lower() not in suffixes or args.output.exists():
        parser.error("Provide a new .tif output path for GeoTIFF input or .npz for arrays.")
    if args.pre and not args.post:
        parser.error("--pre requires --post.")
    if args.post and (args.linear_power or args.tile_id):
        parser.error("GeoTIFF input uses native linear power and requires no --tile-id.")
    if args.post and args.recall_study and args.recall_study != "after-only" and not args.pre:
        parser.error("Before-and-after recall study predictions require --pre.")
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.post:
            geotiff(args.post,args.pre,args.output,args.model_dir,args.recall_study)
        else:
            tile = select_tile(args.input, args.tile_id)
            if args.linear_power:
                from acquire import pool_radar
                tile, _ = pool_radar(tile)
            results = predict_maps(tile, args.model_dir, args.recall_study)
            arrays = {}
            for mode, (score, mask, _) in results.items():
                prefix = mode.replace("-", "_") + "_" if len(results) > 1 else ""
                arrays[prefix+"score"] = score
                arrays[prefix+"flood_mask"] = mask
            with tempfile.TemporaryDirectory(dir=args.output.parent) as scratch:
                temp = Path(scratch)/"prediction.npz"
                np.savez_compressed(temp, **arrays)
                temp.replace(args.output)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
