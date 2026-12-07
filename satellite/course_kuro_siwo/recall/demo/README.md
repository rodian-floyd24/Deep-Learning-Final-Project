# Kuro Siwo flood-mapping demo

Use the same radar tile to compare **after-only spatial boosting**, **before-and-after spatial boosting**, and the **paired binary CNN**. Each model uses its frozen cutoff selected to reach 80% mean flood recall on the validation events. The after-only boosting cutoff is 0.079205744, paired boosting uses 0.046747066, and the paired CNN uses 0.097462118. [Exact cutoffs](../validation_freeze.json)

## Run the predictor

From the `course_kuro_siwo` directory, run the France example with Python 3.12 and the study dependencies. GeoTIFF inference uses Rasterio and the CNN uses PyTorch.

```sh
python3 predict.py --recall-study paired-comparison \
  --pre recall/demo/native/france_before_vv_vh.tif \
  --post recall/demo/native/france_after_vv_vh.tif \
  --output /tmp/france_paired_comparison.tif
```

The output path must be new. Use the `peru` input pair to reproduce the Peru example. Each input is an aligned, georeferenced 224 × 224 tile with two bands in linear power, VV followed by VH. The output keeps the same footprint on the 112 × 112 model grid.

| GeoTIFF band | Contents |
|---|---|
| 1 | Paired boosting flood score |
| 2 | Paired boosting flood mask |
| 3 | Paired CNN flood score |
| 4 | Paired CNN flood mask |

In the mask bands, 1 marks predicted new flooding and 0 marks background. GeoTIFF uses −9999 for cells outside coverage. For the CNN alone, use `--recall-study paired-cnn`. To compare the two boosting maps, use `--recall-study both`. The single boosting modes are `after-only` and `before-and-after`. After-only can run with just the after image. A comparison uses both images so the maps share the same valid footprint.

To use prepared arrays, replace the two GeoTIFF arguments with `--input recall/data/fresh_tiles.npz --tile-id <tile-id>` and give the output an `.npz` extension. The archive stores a score and a mask for each requested mode. Missing support uses NaN for scores and −1 for masks.

[France paired comparison](france_paired_comparison.tif) · [Peru paired comparison](peru_paired_comparison.tif) · [Input provenance](native/)

## Read the comparison

The slide shows one aligned tile in each row. The counts compare the two paired models on all 16 sampled tiles per flood. Gold marks dry-land false alarms, purple marks permanent-water false alarms, and orange marks missed flooding.

| Flood | Missed flood, boosting → CNN | Land false alarms, boosting → CNN | Permanent-water false alarms, boosting → CNN |
|---|---:|---:|---:|
| France (492) | 32 → 102 | 6,868 → 82,364 | 1,649 → 4,258 |
| Peru (1111010) | 17,237 → 15,979 | 65,535 → 73,509 | 741 → 650 |

The CNN's gold and purple areas in France show its false alarms on dry land and permanent water. In Peru, the orange area shows where it missed flooding. The CNN missed fewer flood cells on the pictured Peru tile and across the event sample. The gold area also shrank on that particular tile, while the CNN raised more land false alarms across the full 16-tile sample. [Map panels and selection rules](maps/maps.json) · [Event results](../results/test_by_event.csv)

## Verify the outputs

`python3 recall/demo/make_maps.py` regenerates the slide panels from the frozen scores and reference labels. `python3 recall/demo/verify_paired_comparison.py` checks the two GeoTIFFs against the issued predictions. The masks match exactly on both example tiles. The largest CNN score difference from the original batched inference is under 0.0000003. The earlier verification covers the two boosting modes across all 32 sampled France and Peru tiles. [Paired comparison verification](paired_comparison_verification.json) · [Boosting verification](verification.json)
