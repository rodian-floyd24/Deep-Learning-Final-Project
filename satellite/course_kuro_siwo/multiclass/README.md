# Three-class flood-mapping CNN

The follow-up tests whether teaching the CNN to recognize **dry land**, **permanent water**, and **new flooding** improves its flood map. It compares the new U-Net with the frozen paired binary CNN and paired spatial boosting. All three models see the same before-and-after VV/VH radar. [Analysis protocol](protocol.json)

## Training and validation

The new model shares the binary CNN’s encoder, decoder, 4 × 4 input fold, normalization, training events, validation events, seed, radar flips, and 10-epoch AdamW schedule. It produces three logits per cell. The loss combines 65% three-class cross-entropy with 35% soft Dice loss for the flood class. Both terms ignore unlabeled cells. The change adds permanent-water supervision and changes how the network models the three class probabilities.

We select the checkpoint using mean flood overlap (IoU) across validation floods with reference flooding. For that checkpoint, we use the highest validation score cutoff that reaches 80% mean flood recall. The two comparators keep their earlier frozen cutoffs from the same validation procedure. Scoring converts the new CNN’s flood-class softmax score to a binary flood mask so all arms predict the same outcome. [Original validation cutoffs](../recall/validation_freeze.json)

Training used 286 Kuro Siwo tiles and validation used 66. Epoch 6 had the best validation grid IoU (29.82%). Its frozen flood cutoff is **0.06117020547389984**, which achieved 80.02% mean validation recall. The training set included 2,901,251 labeled dry-land cells, 145,384 permanent-water cells, and 443,266 newly flooded cells. [Saved checkpoint](model/checkpoint.pt) · [Training history](model/history.csv) · [Model freeze](model/freeze.json)

## Independent evaluation

The external cohort draws from the public GEOID-Flood v1.1 held-out activations. Its event dates follow the Kuro Siwo cohorts. The acquisition code chooses source tiles and crop locations from publisher metadata, matches the 112 × 112 model grid, and retains common radar coverage for all arms. The evaluation tests transfer across data sources and samples locations within each held-out flood. It uses GEOID-Flood’s own paired radar processing and reference annotations. [Evaluation cohort and preprocessing](fresh_data/README.md) · [GEOID-Flood paper](https://arxiv.org/abs/2608.02315)

All nine acquired activations occurred in 2026 and are distinct from the earlier Kuro Siwo floods. A footprint screen found one candidate source tile in Greece that may cover previously sampled terrain. Before scoring, we excluded its entire activation (EMSR868) from the primary comparison, leaving **eight activations and 256 crops**. We also report the results for all nine activations as a sensitivity check. [Geographic screening](fresh_data/qa.json) · [Primary cohort decision](primary_cohort.json)

Compute mean recall and IoU by giving each flood containing reference flooding equal weight. Count missed flood cells and false alarms on dry land and permanent water separately. The two false-alarm rates divide by their own reference-class totals. Report how many floods fall below 80% actual recall so the event average does not hide individual failures.

## Results

**The three-class CNN improved average flood overlap slightly and reduced dry-land false alarms, while losing recall and raising permanent-water false alarms.** Paired boosting had the highest overlap and the lowest rates of both false-alarm types.

| Paired model | Mean flood IoU | Mean flood recall | Missed flood cells | Land false alarms | Permanent-water false alarms | Floods below 80% recall |
|---|---:|---:|---:|---:|---:|---:|
| Spatial boosting | **37.10%** | 78.67% | 7,665 | **113,451 (8.48%)** | **15,904 (51.93%)** | 3 of 7 |
| Binary CNN | 15.47% | **81.93%** | **5,847** | 591,067 (44.17%) | 23,816 (77.76%) | 2 of 7 |
| Three-class CNN | 16.50% | 78.60% | 10,335 | 506,518 (37.85%) | 26,778 (87.43%) | 3 of 7 |

Seven of the eight primary activations had labeled flooding in their sampled crops and enter the mean recall and overlap. The remaining Portugal activation (EMSR864) contributes to false-alarm counts. The pooled class totals are 140,078 new-flood cells, 1,338,285 dry-land cells, and 30,628 permanent-water cells. All three models use these same denominators. [Primary comparison](results/fresh/primary_comparison.csv) · [Primary results by activation](results/fresh/primary_by_event.csv)

- The three-class CNN raised mean IoU by **1.03 percentage points** compared with the binary CNN. It raised fewer dry-land false alarms in **all eight activations**, with **84,549 fewer** in total.
- It also missed **4,488 additional flood cells** and raised **2,962 additional permanent-water false alarms**. Mean recall fell from **81.93% to 78.60%**. Colombia (EMSR865) accounted for 3,473 of the net additional flood misses. Portugal (EMSR864) accounted for 2,117 additional permanent-water false alarms.
- Adding the Greek activation back gave the same ordering. Binary and three-class mean recall were 84.06% and 81.18%, mean IoU was 15.16% and 16.47%, and paired boosting still led on IoU at 34.24%. The three-class CNN again reduced land false alarms and increased permanent-water false alarms. [Nine-activation comparison](results/fresh/comparison.csv)

This run showed a trade-off at the Kuro Siwo validation cutoffs. The three-class model improved overlap relative to the binary CNN but fell short of the planned recall-preservation criterion. Paired boosting led on overlap in all seven primary activations with labeled flooding. This is one training run and one external sample using a different reference publisher. The false-alarm rates describe each model at its realized recall on those floods. [Issued predictions and cutoff receipt](results/fresh/issue.json) · [Full machine-readable results](results/fresh/summary.json)

## Reproduce

See the follow-up for the score-level diagnosis and the validation-tuned class weights on a separate eight-activation test. [Class-weighted CNN study](weighted/README.md)

Follow the [reproduction guide](../../REPRODUCE.md) for the isolated output paths and data acquisition order. Run from the `course_kuro_siwo` directory with the project’s Python dependencies.

```sh
python3 multiclass/train.py
python3 multiclass/compare.py issue
python3 multiclass/compare.py score
```

Use the [external-cohort instructions](fresh_data/README.md) to prepare the paired inputs and separate reference masks. The issue command verifies the frozen models, threshold files, input grid, and cohort before saving forecasts. The score command verifies those forecasts and then opens the labels.
