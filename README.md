# Deep Learning Final Project

This project compares neural networks with conventional models in two supervised flood studies. It starts with **how much a paid flood claim costs** and moves to **which parts of a radar image newly flooded**. That switch gives the course’s convolutional networks a spatial task where nearby pixels and flood boundaries matter.

## 1. FEMA flood claim severity

The target was the positive observed building payment on a Florida National Flood Insurance Program claim, measured in constant 2025 dollars. The study audited the public claim records, built features, split by loss year, and compared ordinary least squares, a Gamma GLM, and a multilayer perceptron. The later intake studies tested whether weather and storm information available when the claim opened could improve forecasts.

| Original Florida test, 46,414 claims | RMSE per claim |
|---|---:|
| Ordinary least squares | **$256,381** |
| Gamma GLM | $260,815 |
| Multilayer perceptron | $262,719 |

Gamma led on validation RMSE. On the original test, OLS led on RMSE and Gamma led on MAE. All three underestimated the total observed payments. The intake follow-ups tested rainfall, text, radar, large-claim adjustments, and storm surge. The tested surge adjustment narrowed the dollar gap and raised equal-storm RMSE, so the no-rain hybrid remained the default for that workflow. [FEMA study and evidence](fema/README.md) · [FEMA presentation](presentation/fema-claim-severity.pptx)

## 2. Why the project moved to satellite radar

Claim severity uses a row of tabular features to predict one dollar amount. Radar flood mapping supplies an image and a reference label for each cell. A U-Net learns spatial features with convolution, uses pooling for a wider view, and uses skip connections to recover details for the final map. We kept strong conventional benchmarks to test whether that learning improved predictions on whole held-out floods.

## 3. Satellite flood mapping

1. **Sen1Floods11 water-mapping pilot.** Compare a compact U-Net with thresholding, pixel logistic regression, and spatial gradient boosting. This pilot detects surface water, including permanent water. [Pilot](satellite/course_flood_mapping/README.md)
2. **Kuro Siwo new-flood mapping.** Compare after-only and before-and-after radar with the same label target. Hold out whole flood activations. [Original benchmark and model training](satellite/course_kuro_siwo/README.md)
3. **Validation recall and error analysis.** Freeze model cutoffs at an 80% mean validation recall target, then score 15 new Kuro Siwo events. Use the France and Peru maps to show where false alarms and misses occur. [Recall comparison](satellite/course_kuro_siwo/recall/README.md) · [France and Peru demo](satellite/course_kuro_siwo/recall/demo/README.md)
4. **GEOID-Flood external tests.** Train a three-class CNN to distinguish dry land, permanent water, and new flooding. Diagnose its errors, tune class weights on Kuro Siwo validation, and test the frozen models on a separate set of eight GEOID-Flood activations. [Three-class experiment](satellite/course_kuro_siwo/multiclass/README.md) · [Class-weighted experiment](satellite/course_kuro_siwo/multiclass/weighted/README.md)

On the 15-event Kuro Siwo test, paired boosting led paired U-Net on mean flood IoU, **40.1% versus 13.7%**. On the separate eight-event GEOID-Flood test, class weighting raised the three-class CNN’s mean IoU from **3.47% to 6.14%**, with mean recall near **73.5%**. Paired boosting led that test at **15.13% IoU**. These scores describe sampled radar footprints. [Satellite study and evidence](satellite/README.md) · [Final satellite presentation](presentation/satellite-flood-mapping.pptx)

![Measured overlap, recall, and false alarms for six model and radar-input combinations on the 15 held-out Kuro Siwo floods](satellite/course_kuro_siwo/recall/results/comparison.png)

## 4. Reproduce the work and review the evidence

- Start with the [FEMA reproduction guide](fema/README.md) or the [satellite reproduction guide](satellite/README.md). Each study describes its input files, environment, and training or evaluation order.
- The [paired U-Net training history](satellite/course_kuro_siwo/cnn/paired/history.csv) records all ten epochs. A later run reproduced the original epoch log, checkpoint, and saved predictions byte for byte. [Training reproduction receipt](satellite/course_kuro_siwo/results/paired_training_reproduction.json)
- The repository ships code, aggregate results, selected fitted models, and sample radar maps. The study guides identify the upstream datasets and local inputs for larger reproductions. [Presentations and source attribution](presentation/README.md)
