# Class-weighted flood segmentation

This study follows up on the three-class CNN’s extra flood misses and permanent-water false alarms. It diagnoses the pattern on the previously evaluated floods, then compares a validation-tuned class-weighted CNN with the unweighted three-class CNN, binary CNN and spatial boosting on fresh whole flood activations. All four models use paired Sentinel-1 radar. [Protocol](protocol.json)

## Why the errors changed

On the earlier GEOID-Flood cohort, the three-class CNN dropped 6,547 flood detections that the binary CNN made and recovered 2,059 that the binary CNN missed. It raised 4,950 new permanent-water false alarms and removed 1,988. Colombia accounted for 3,473 of the 4,488 net additional flood misses. Portugal accounted for 2,117 of the 2,962 net additional permanent-water false alarms.

The three-class CNN scored dry land highest on **all 6,547 newly missed flood cells**. It also flagged **3,842 of 4,950 newly flagged permanent-water cells** at its flood cutoff even though its dry-land or permanent-water score was higher. The decision rule flags cells by their flood score. The highest-scoring class provides a separate view of what the network learned.

The three-class CNN also ordered flood and permanent-water cells less effectively. The pooled flood-versus-permanent-water ROC AUC fell from **0.859 to 0.677**. Matching the binary model’s 81.93% realized recall retrospectively would have raised the three-class model’s permanent-water false-alarm rate to **89.81%**, compared with **77.76%** for the binary CNN. A threshold change alone therefore leaves a larger permanent-water error at the same recall on these cells. These diagnostics describe the earlier comparison. The new test uses the original validation-only cutoffs for all frozen comparators. [Diagnostic report and exact counts](diagnostic/README.md) · [Score separation chart](diagnostic/flood_vs_permanent_water.png)

Permanent water made up 4.2% of the labeled Kuro Siwo training cells, versus 12.7% for new flooding and 83.1% for dry land. That imbalance motivates greater training weight for the two rarer classes. The diagnosis identifies the score and decision behavior. It cannot isolate the effects of class frequency from the loss, checkpoint selection, or the shift to a different reference publisher.

## Validation tuning

Keep the existing U-Net and training schedule. The loss is 65% three-class cross-entropy and 35% flood Dice. Apply class weights only to cross-entropy. The grid fixes dry land at 1, varies permanent water over 2, 4 and 8, and varies flooding over 1 and 2. Fit all six combinations on the original Kuro Siwo training activations with the same seed, preprocessing, flips and ten epochs.

Select each candidate’s checkpoint by the original validation flood-overlap rule. For that checkpoint, choose the highest score cutoff that reaches **80% mean recall across the original validation floods**. Rank candidates that match or improve the unweighted model’s validation flood-miss and permanent-water false-alarm counts first, then rank by validation flood IoU. This puts the two observed failure modes into the choice of weights. If no weighted candidate meets both validation checks, select the candidate with highest validation IoU and report the shortfall.

**The selected weights were 1 for dry land, 8 for permanent water, and 1 for flooding.** Both candidates with water weight 8 reduced validation misses and permanent-water false alarms. The selected run had the higher mean overlap at the recall-target cutoff, 13.40% versus 12.85%. Epoch 10 and a cutoff of 0.07017355412244797 gave 80.02% mean validation recall. Compared with the unweighted CNN, validation misses fell from 2,373 to 1,687 and permanent-water false alarms fell from 20,557 to 18,732. [All six validation runs](model/validation_grid.csv) · [Training history](model/history.csv) · [Frozen checkpoint](model/checkpoint.pt) · [Validation receipt](model/freeze.json)

## Fresh-flood evaluation

The fresh sample contains eight previously unused whole GEOID-Flood activations from September 2025 through January 2026. Take 24 crops per activation from two selected radar footprints. Use geography and acquisition dates to screen for terrain overlap and related flood episodes. The original Kuro Siwo data supply all training and validation labels. [Fresh cohort and sampling](fresh_data/README.md) · [GEOID-Flood paper](https://arxiv.org/abs/2608.02315)

Compare the four frozen forecasts on identical paired-radar support, using mean flood recall and IoU across activations with labeled flooding and pooled counts by reference class. Report realized recall and both false-alarm rates because the four cutoffs may transfer differently.

## Fresh-flood results

**Class weighting improved the three-class CNN at its frozen cutoff.** It reduced both types of false alarm and lowered pooled missed flooding. Mean recall moved from 73.54% to 73.52%. Paired boosting retained the highest flood overlap and the lowest false-alarm rates.

| Paired model | Mean flood IoU | Mean flood recall | Missed flood cells | Land false alarms | Permanent-water false alarms |
|---|---:|---:|---:|---:|---:|
| Spatial boosting | **15.13%** | 72.57% | 2,150 | **41,722 (4.12%)** | **29,912 (57.85%)** |
| Binary CNN | 3.15% | 72.91% | **1,986** | 419,789 (41.41%) | 41,405 (80.07%) |
| Unweighted three-class CNN | 3.47% | **73.54%** | 2,926 | 364,234 (35.93%) | 46,301 (89.54%) |
| Class-weighted three-class CNN | 6.14% | 73.52% | 2,774 | 184,373 (18.19%) | 39,611 (76.60%) |

Mean recall and IoU give equal weight to each of the seven activations containing labeled flooding. The eighth, Italy EMSR843, still contributes to false-alarm totals. The shared reference cells include 22,643 new-flood, 1,013,681 dry-land and 51,710 permanent-water cells. Bolivia accounts for 67.6% of the pooled flood cells, so counts and equal-activation recall answer different questions. [Comparison table](results/comparison.csv) · [Coverage by activation](results/event_coverage.csv)

Compared with the unweighted three-class CNN, weighting yielded **152 fewer missed flood cells**, **179,861 fewer land false alarms**, and **6,690 fewer permanent-water false alarms**. Land false alarms fell in all eight activations and permanent-water false alarms fell in seven. Mean IoU rose **2.67 percentage points**. Recall rose in four activations, held steady in one, and fell in two. Mexico, Sri Lanka, and the Albania/Montenegro activation each fell below 80% recall for every model. The same 80% validation target yielded different realized recall on these fresh floods. [Per-activation results](results/by_event.csv) · [Forecast and scoring receipts](results/summary.json)

The comparison covers one training run per weighting combination and the sampled footprints of these eight external activations. It supports weighting as a way to reduce this CNN’s false alarms while largely keeping its average recall on this cohort. Boosting led on overlap in this comparison.

## Reproduce

Follow the [reproduction guide](../../../REPRODUCE.md) for the isolated output paths and data acquisition order. Run from the `course_kuro_siwo` directory with the project’s Python dependencies.

```sh
python3 multiclass/weighted/diagnostic/diagnose.py
python3 multiclass/weighted/train_weighted.py
```

Follow the [acquisition instructions](fresh_data/README.md) to stage the fresh radar. Run `python3 multiclass/weighted/evaluate.py issue`, then prepare the separately stored reference masks. Run `python3 multiclass/weighted/evaluate.py score` to open those masks and compare the four issued maps.
