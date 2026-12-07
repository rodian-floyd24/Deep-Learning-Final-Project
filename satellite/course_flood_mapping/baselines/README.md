# Conventional water-mapping baselines

All three models use the benchmark's Sentinel-1 VV/VH radar input on its 128 × 128 working grid. The output is a mask of surface water visible in the acquisition, including rivers and other permanent water.

| Baseline | Inputs and fitting |
| --- | --- |
| VH Otsu threshold | Uses a 256-bin histogram of each tile's observed VH values. A cutoff maximizes between-class variance, and the darker side is mapped as water. This uses no training labels. |
| Raw-pixel logistic regression | Predicts water probability from the pixel's standardized VV and VH values. |
| Spatial gradient boosting | Uses VV, VH, the VV–VH difference, and each band's local mean and standard deviation in 3 × 3, 7 × 7 and 15 × 15 windows. The learned tree model can exploit spatial context through these supplied features. |

The supervised models use the same deterministic sample of up to 2,048 labeled pixels per training tile. Neighborhood statistics ignore missing radar observations. Each supervised probability threshold comes from the same fixed grid, 0.05 through 0.95 in increments of 0.05. Selection maximizes mean water intersection over union with equal weight per validation event. It pools valid pixels within each event before computing that event's score. The independent test labels remain in a separate file during model training and map generation.

Run `python3 course_flood_mapping/baselines.py all` from the project root after raster acquisition. The model bundle, validation sweep, selected thresholds and issued test masks appear here. For inference on another processed tile, import `load_artifact` and `predict_array` from `baselines.py`. Pass a channel-first float array with shape `[2,H,W]`, with VV followed by VH, with dB backscatter on the benchmark's working grid and NaN for unavailable radar data. The outputs include masks, supervised water probabilities and radar-valid support. Treat a masked-out radar pixel as unavailable.

The Otsu baseline follows [Nobuyuki Otsu's histogram threshold method](https://doi.org/10.1109/TSMC.1979.4310076). Imagery and reference data come from [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11).
