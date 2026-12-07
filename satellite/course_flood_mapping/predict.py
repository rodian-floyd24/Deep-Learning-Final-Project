"""Predict a georeferenced surface-water map from a calibrated VV/VH radar tile."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import tempfile

import numpy as np

from sar_raster import BLOCK_SIZE, pool_radar

HERE = Path(__file__).resolve().parent
SOURCE_SIZE = 512
WORKING_SIZE = SOURCE_SIZE // BLOCK_SIZE
NO_DATA = -9999.0


def run_model(raw, name, artifact=None):
    valid = np.isfinite(raw).all(axis=0)
    if raw.shape != (2, WORKING_SIZE, WORKING_SIZE) or not valid.any():
        raise ValueError("Provide a model-grid VV/VH tile with valid coverage.")
    if name == "cnn":
        import torch
        from cnn import load_checkpoint, predict_array
        torch.set_num_threads(2)
        model, metadata = load_checkpoint(artifact or HERE / "cnn" / "checkpoint.pt")
        probability = predict_array(raw, model, metadata)
        threshold = float(metadata["threshold"])
        mask = probability >= threshold
    else:
        from baselines import load_artifact, otsu_vh, predict_array
        if name == "otsu":
            probability = None
            mask = otsu_vh(raw, valid)
            threshold = None
        else:
            model = load_artifact(artifact or HERE / "baselines")
            results = predict_array(raw, model)
            probability, mask = results[name + "_probability"], results[name]
            threshold = float(model["thresholds"][name])
    if probability is not None and (probability.shape != valid.shape or not np.isfinite(probability[valid]).all()):
        raise ValueError("Model returned invalid water scores.")
    return probability, mask, valid, threshold


def geotiff(input_path, output_path, name, artifact):
    try:
        import rasterio
    except ModuleNotFoundError as error:
        if error.name != "rasterio":
            raise
        sys.path.insert(0, str(HERE / ".deps"))
        try:
            import rasterio
        except ModuleNotFoundError as failure:
            raise ValueError("Install rasterio and its dependencies to use the GeoTIFF interface.") from failure
    from affine import Affine

    with rasterio.open(input_path) as source:
        if source.count != 2 or source.shape != (SOURCE_SIZE, SOURCE_SIZE) or source.crs is None:
            raise ValueError("Expected a georeferenced 512×512, two-band Sentinel-1 GeoTIFF.")
        raw = source.read(masked=True, out_dtype="float32").filled(np.nan)
        transform = source.transform * Affine.scale(BLOCK_SIZE, BLOCK_SIZE)
        crs = source.crs
    prepared, _ = pool_radar(raw)
    probability, mask, valid, threshold = run_model(prepared, name, artifact)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent) as scratch:
        tmp = Path(scratch) / output_path.name
        with rasterio.open(
            tmp, "w", driver="GTiff", width=WORKING_SIZE, height=WORKING_SIZE,
            count=2 if probability is not None else 1, dtype="float32", crs=crs,
            transform=transform, nodata=NO_DATA, compress="deflate",
        ) as dst:
            if probability is not None:
                dst.write(np.where(valid, probability, NO_DATA).astype("float32"), 1)
                dst.set_band_description(1, "Surface-water model score")
            layer = 1 if probability is None else 2
            dst.write(np.where(valid, mask, NO_DATA).astype("float32"), layer)
            dst.set_band_description(layer, "Surface-water mask (1 water, 0 land)")
            dst.update_tags(
                predictor=name, source_band_order="VV,VH", source_unit="dB",
                threshold="Per-tile VH Otsu" if threshold is None else str(threshold),
                working_grid="4x4 blocks of native cells", target="Surface water",
            )
        tmp.replace(output_path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Sentinel-1 GRD VV then VH in dB")
    parser.add_argument("--output", type=Path, required=True, help="Output GeoTIFF")
    parser.add_argument("--model", choices=("cnn", "spatial_tree", "logistic", "otsu"), required=True)
    parser.add_argument("--artifact", type=Path, help="Optional path to a CNN checkpoint or a baseline artifact directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output path already exists.")
    if args.output.suffix.lower() not in {".tif", ".tiff"}:
        parser.error("Output must use a .tif or .tiff extension.")
    try:
        geotiff(args.input, args.output, args.model, args.artifact)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
