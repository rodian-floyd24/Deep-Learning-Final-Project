# Why Burketown’s paired radar missed more flooding

Paired spatial boosting detected less reference flood on all 14 sampled tiles in activation 562. It lost **35,981 net detections of labeled flood** and removed **8,390 net false positives**. Flood intersection over union (IoU) fell from **62.4% to 20.1%**, and recall fell from **78.0% to 22.6%**. The original frozen predictions were used as issued.

| Metric on the same labeled cells | Post only | Before and after |
|---|---:|---:|
| Labeled flood detected, out of 64,939 | 50,636 | 14,655 |
| Labeled flood missed | 14,303 | 50,284 |
| Land flagged as flood, out of 92,500 | 14,315 (15.5%) | 7,204 (7.8%) |
| Permanent water flagged as flood, out of 1,947 | 1,894 (97.3%) | 615 (31.6%) |
| Precision among predicted flood cells | 75.8% | 65.2% |
| Flood recall | 78.0% | 22.6% |
| Flood IoU | 62.4% | 20.1% |

The paired model turned off **36,539** cells that the post-only model had correctly detected and recovered **558** flood cells that the post-only model had missed. The lower false-alarm count came with a larger loss of correct detections, so precision fell too. IoU counts both kinds of error in its denominator.

## How widespread was the drop?

Paired recall fell on **14 of 14 tiles**. Median per-tile recall fell from **94.4% to 35.7%**. The paired model’s per-tile recall ranged from **4.2% to 91.5%**. The five tiles with the most reference flood contained **76.5% of all flood cells** and accounted for **81.6% of the net detection loss**. The biggest loss was archive tile `000846`, where recall fell from **71.5% to 4.2%** on 11,604 labeled flood cells. [Tile counts](tile_counts.csv) · [Tile recall chart](burketown_tile_recall.png)

## What do the two image dates show?

All 14 tiles come from the same area around Burketown, Australia. The before acquisition was **August 19, 2021**, 163 days before the catalogued flood date of **January 29, 2022**. The after acquisition was **February 3, 2022**, five days after that date. Every image pair therefore spans **168 days**. The shared dates give no within-event comparison with a shorter gap.

The paired model gave the 36,539 dropped flood cells a median score of **0.040**, below its validation-selected cutoff of **0.45**. Their median VH radar change was **+0.62 dB**, while flood cells detected by both models changed **−0.64 dB**. These are observed differences in the input signal and score. The before image, the fitted model and the cutoff all differ between the two arms, and this sample does not isolate the contribution of any one factor. [Exact counts and score diagnostics](diagnostic.json)

Run `python3 recall/australia/diagnose.py` from `course_kuro_siwo` to reproduce the audit. It checks the issued file hashes, exact tile IDs, pixel counts and frozen thresholds against the original scoring records. [Original event scores](../../results/test_scores.csv)
