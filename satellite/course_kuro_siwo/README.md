# Kuro Siwo before-and-after radar experiment

This comparison tests two effects on the same flood labels: the effect of giving a model a before image, and the effect of changing the architecture. It compares pixel logistic regression, spatial gradient boosting, and the compact course CNN. Each model has an after-only fit and a before-and-after fit.

## Dataset and target

Kuro Siwo provides Sentinel-1 VV/VH before and after flood events with separate labels for land, permanent water, and new flooding. The learning target is the new-flood class. Land and permanent water both count as background. An invalid label stays outside both fitting and scoring. Native label code 3 is the publisher’s no-data value and maps to the ignored class. [Publisher data card](https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset) · [Paper and event split](https://proceedings.neurips.cc/paper_files/paper/2024/file/43612b0662cb6a4986edf859fd6ebafe-Paper-Datasets_and_Benchmarks_Track.pdf)

For each eligible tile, use the most recent verified radar image dated before the event as the before observation. Convert positive GRD linear power to dB and average over shared 2×2 source blocks. Each block needs at least two jointly supported source pixels. Downsample the publisher mask by strict majority over valid supported cells. All six arms score the same supported pixels. The native and model grids are 224×224 and 112×112 respectively.

Event assignments come from activation IDs. The published activation lists, event-level acquisition receipt and exact sample plan are in the data folder. The bounded sample used 286 training tiles from 12 floods, 66 validation tiles from six floods, and 140 test tiles from all ten official test floods. The test tiles are 14 per flood. The test masks are stored separately. The frozen development and test archives retain tile IDs, meaning each pair of models can be evaluated on identical locations.

## Comparison

- Logistic regression sees the VV and VH radar values for each supplied date.
- Spatial boosting adds neighborhood means and standard deviations, within-date polarization difference and, for paired images, radar changes.
- Both CNN arms share the same architecture and weight initialization. The after-only CNN receives constant zeros in the standardized before channels. Each paired input can vary in all four channels.

Model choices and score thresholds use validation floods. For each test event, flood IoU is the number of correctly mapped flood cells divided by all cells marked as flooded in either the model or reference. The primary score averages event-level IoU equally over events with labeled flood pixels. We applied that convention to validation after finding a sampled activation with zero flood pixels in the development masks. This keeps the set of events fixed across candidate thresholds. The same convention was locked before opening test labels. Events without reference flood still count in the false-alarm and pooled metrics. The permanent-water error rate divides the number of permanent-water cells flagged as flood by the number labeled permanent water in the reference. The event table reports the numerator and denominator, and the summary also includes a pooled rate and an equal-event rate.

## Results on the ten held-out floods

| Model | Radar input | Equal-flood IoU | Permanent water flagged | Flood recall, pooled |
| --- | --- | ---: | ---: | ---: |
| Logistic regression | After only | 49.7% | 42,138 of 47,583 (88.6%) | 86.4% |
| Logistic regression | Before and after | 55.3% | 15,174 of 47,583 (31.9%) | 61.2% |
| Spatial boosting | After only | 51.1% | 43,583 of 47,583 (91.6%) | 82.0% |
| **Spatial boosting** | **Before and after** | **61.0%** | **10,397 of 47,583 (21.9%)** | 54.5% |
| Compact CNN | After only | 45.6% | 38,408 of 47,583 (80.7%) | 79.0% |
| Compact CNN | Before and after | 46.2% | 14,807 of 47,583 (31.1%) | 65.0% |

The before image improved mean flood IoU by **5.6 percentage points** for logistic, **9.9** for spatial boosting and **0.7** for the CNN. It reduced permanent-water false alarms in every model family. The paired CNN beat its after-only fit in six floods and had lower IoU than the strongest paired baseline in every test flood. Its permanent-water error fell substantially, and its pooled recall also fell.

Spatial boosting with both dates was the validation choice and the best held-out arm by the prespecified equal-event metric. Its cutoff is **0.45**. It beat its after-only fit in **nine of ten floods** and reduced permanent-water false alarms by **33,186** working-grid pixels. Flood recall fell from **82.0% to 54.5%**. The Australia event was the exception to the event-level IoU improvement. It held **45.2% of the reference flood pixels** in this sample. After-only logistic had the highest pooled pixel IoU (**58.2%**, versus **45.5%** for the saved model). That weighting favors performance on events with larger flood unions. The study uses equal weighting across floods for its decision.

[Comparison chart](results/radar_comparison.png) · [Scores and confusion counts by flood](results/test_scores.csv) · [Effect of the before image by flood](results/before_image_deltas.csv) · [Frozen scoring receipt](results/summary.json)

## Use the saved model

The saved winner is the paired spatial boosting arm in [best_model](best_model/manifest.json), with its cutoff, input contract and artifact hashes. The predictor accepts a prepared VV/VH dB array from the study, a native linear-power array with `--linear-power`, or a georeferenced radar tile. Prepared paired tiles use channel order `pre VV, pre VH, post VV, post VH`. Pixels outside radar coverage have a mask value of −1 in array output.

From this directory, use the documented example or give the predictor your own input. GeoTIFF input requires 224×224 aligned VV/VH rasters in linear power. A before-and-after model requires both dates. The output GeoTIFF preserves the ground footprint and has a score band and binary mask band on the 112×112 working grid.

```sh
python3 predict.py --post after_vv_vh.tif --pre before_vv_vh.tif --output flood_map.tif
```

The output is a new-flood map for the observed radar scene. The scores refer to the Kuro Siwo label convention and the held-out event sample. The example map was reproduced from the source radar and verified against the issued prediction. [Before image](results/example/before_vv_vh.tif) · [After image](results/example/after_vv_vh.tif) · [Output flood map](results/example/flood_map.tif) · [Prepared array](results/example/prepared_radar.npz) · [Example verification](results/example/receipt.json)

Use `--recall-study both` to compare the two boosting maps, or use `--recall-study paired-comparison` to compare boosting with the frozen paired CNN. The demo includes the France and Peru radar tiles, GeoTIFF outputs and annotated map panels. [Run the flood-mapping demo](recall/demo/README.md)

A separate experiment fits a three-class CNN and evaluates whether the dry-land and permanent-water labels improve mapping on later GEOID-Flood activations. [Three-class CNN results](multiclass/README.md)

## Reproduce

Run these commands in an isolated copy using the [reproduction guide](../REPRODUCE.md).

The model scripts use Python 3.12 with NumPy, scikit-learn, LightGBM, PyTorch, SciPy, requests, Matplotlib, and joblib. Rasterio is required for GeoTIFF output. The training scripts read `data/tiles.npz`. After all predictions are frozen, the evaluator reads `data/test_labels.npz`.

```sh
python3 baselines.py all
python3 cnn.py
python3 freeze_and_save.py gather
python3 evaluate.py
python3 freeze_and_save.py save
```
