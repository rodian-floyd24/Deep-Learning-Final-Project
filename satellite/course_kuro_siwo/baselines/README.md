# Kuro Siwo conventional baselines

The four models use the same sampled training pixels, the same validation events and the same scored support on each test tile. Class 2 is new flooding. Classes 0 and 1, land and permanent water, are both negative during training.

| Model | After image | Before-and-after images |
| --- | --- | --- |
| Logistic regression | Post-event VV and VH | Both bands from both images |
| Spatial boosting | Post-event bands, VV minus VH, and each band's local mean and standard deviation | Both acquisitions, same-date VV minus VH, post minus pre per band, and local means and standard deviations of all image and change channels |

We use windows of 3, 7 and 15 model-grid pixels for the spatial predictors. A post-only feature always uses the post-event radar, including for the local statistics. The comparison scores all arms on the common paired radar and label support. The training sample has a cap of 768 pixels per tile and 350,000 across the split, selected with seed 2601 without using class labels to select coordinates.

Logistic regression uses training-only feature scaling and an L2 penalty with C = 1. Spatial boosting uses 100 fixed LightGBM trees, 31 leaves per tree and learning rate 0.08. Each arm selects a cutoff from 0.05 to 0.95 by equal-event mean flood IoU on validation events with at least one reference flood pixel. The freeze receipt records the validation curves and permanent-water false alarms for each chosen threshold.

From this project folder, fit and issue forecasts using the prepared archive.

```sh
python3 baselines.py all
```

The inference API accepts one prepared dB array. Supply post VV and VH for a post model or pre VV, pre VH, post VV and post VH for a paired model.

```python
from baselines import load_artifact, predict_array

artifact = load_artifact("baselines")
prediction = predict_array(radar_tile, artifact, "spatial_paired")
```

The prediction includes a floating-point score, a binary mask and a radar support mask. Invalid pixels retain a NaN score through the inference API. The issued evaluation archive fills these scores with zero and stores masks in tile ID order. The scoring code uses the withheld reference mask to determine where comparison is valid. The joblib model bundle is intended for use with the local code and the recorded scikit-learn and LightGBM versions.
