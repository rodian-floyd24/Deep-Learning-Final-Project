# Flood risk | Mapping new flooding and estimating insurance payments

**When does a neural network improve a flood forecast?** We tested two tasks separately. One uses satellite radar to locate new flooding. The other estimates how much a paid flood insurance claim will cost. In both, the strongest conventional models set a tough benchmark.

[Run the France and Peru demo](satellite/course_kuro_siwo/recall/demo/README.md) · [Compare flood maps](satellite/course_kuro_siwo/recall/results/comparison.csv) · [Explore the claims study](fema/README.md) · [View the presentations](presentation/README.md)

## Mapping floods from satellite radar

Both models below use radar images from before and after a flood. They found more than 95% of flooded pixels on average across 15 held-out events, yet the U-Net marked much more dry land as flooded.

| Reference map | Gradient boosting | U-Net |
|:---:|:---:|:---:|
| ![Reference labels on a sample from France](satellite/course_kuro_siwo/recall/demo/maps/france_reference.png) | ![Paired boosting predictions and errors on the same area](satellite/course_kuro_siwo/recall/demo/maps/france_before_after.png) | ![Paired U-Net predictions and errors on the same area](satellite/course_kuro_siwo/recall/demo/maps/france_paired_cnn.png) |

*One sample from France. Gold marks false alarms on land, purple marks false alarms on permanent water and orange marks missed flooding.*

| Paired radar model | Flood pixels found (recall) | Map overlap (IoU) |
|---|---:|---:|
| Spatial gradient boosting | 95.2% | **40.1%** |
| U-Net | **95.8%** | 13.7% |

**Why overlap matters.** Recall measures how much of the real flood the model found. Intersection over union (IoU) also penalizes the extra area it marked. We selected cutoffs on validation events, froze them and gave each held-out Kuro Siwo flood equal weight. These results describe sampled tiles from those events. [Results by event](satellite/course_kuro_siwo/recall/results/test_by_event.csv) · [Prediction code](satellite/course_kuro_siwo/predict.py)

## Estimating flood insurance payments

We trained on 2000–2018 Florida National Flood Insurance Program claims, validated on 2019–2020 and tested on **46,414 claims from 2021–2023**. The target was a positive observed building payment in 2025 dollars.

| Model | Root mean squared error | Mean absolute error |
|---|---:|---:|
| Ordinary least squares | **$256,381** | $92,577 |
| Gamma generalized linear model | $260,815 | **$92,313** |
| Multilayer perceptron | $262,719 | $92,415 |

All three underestimated total payments. A small group of large claims drove most of the neural network’s error. **1,522 claims (3.28% of the test set) accounted for 89.05% of its squared error.** The follow-up studies tested weather, storm surge and large-claim adjustments. A surge adjustment narrowed the total dollar gap but increased error when storms received equal weight, so the baseline intake workflow stayed in place.

[Original test results](fema/section4/runs/neural_01/results/test_comparison.csv) · [Error by payment band](fema/section4/runs/neural_01/results/band_diagnostics.csv) · [Claims presentation](presentation/fema-claim-severity.pptx)

## Additional radar experiments

1. **Sen1Floods11 water-mapping pilot.** Compare a compact U-Net with thresholding, pixel logistic regression, and spatial gradient boosting. This pilot detects surface water, including permanent water. [Pilot](satellite/course_flood_mapping/README.md)
2. **Kuro Siwo new-flood mapping.** Compare after-only and before-and-after radar with the same label target. Hold out whole flood activations. [Original benchmark and model training](satellite/course_kuro_siwo/README.md)
3. **Validation recall and error analysis.** Freeze model cutoffs at an 80% mean validation recall target, then score 15 new Kuro Siwo events. Use the France and Peru maps to show where false alarms and misses occur. [Recall comparison](satellite/course_kuro_siwo/recall/README.md) · [France and Peru demo](satellite/course_kuro_siwo/recall/demo/README.md)
4. **GEOID-Flood external tests.** Train a three-class CNN to distinguish dry land, permanent water, and new flooding. Diagnose its errors, tune class weights on Kuro Siwo validation, and test the frozen models on a separate set of eight GEOID-Flood activations. [Three-class experiment](satellite/course_kuro_siwo/multiclass/README.md) · [Class-weighted experiment](satellite/course_kuro_siwo/multiclass/weighted/README.md)

On the separate eight-event GEOID-Flood test, class weighting raised the three-class CNN’s mean IoU from **3.47% to 6.14%**, with mean recall near **73.5%**. Paired boosting led that test at **15.13% IoU**. [Satellite study](satellite/README.md) · [Satellite presentation](presentation/satellite-flood-mapping.pptx)

<details>
<summary><strong>Compare all six radar model and input combinations</strong></summary>

![Overlap, recall and false alarms on the 15 held-out Kuro Siwo floods](satellite/course_kuro_siwo/recall/results/comparison.png)

</details>

## Reproduce the studies

- Start with the [FEMA reproduction guide](fema/README.md) or the [satellite reproduction guide](satellite/README.md). Each study describes its input files, environment, and training or evaluation order.
- The [paired U-Net training history](satellite/course_kuro_siwo/cnn/paired/history.csv) records all ten epochs. A later run reproduced the original epoch log, checkpoint, and saved predictions byte for byte. [Training reproduction receipt](satellite/course_kuro_siwo/results/paired_training_reproduction.json)
- The repository ships code, aggregate results, selected fitted models, and sample radar maps. The study guides identify the upstream datasets and local inputs for larger reproductions. [Presentations and source attribution](presentation/README.md)
