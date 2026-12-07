# Why the three-class CNN changed the flood map

This diagnostic uses the same 256 crops from the eight previously evaluated GEOID-Flood activations. It pairs each cell’s binary-CNN prediction with its three-class CNN prediction at the original validation cutoffs. Seven activations have reference flooding in the sampled crops. The permanent-water comparison includes all eight. [Frozen primary results](../../results/fresh/primary_comparison.csv)

## Which cells changed

| Reference class | Flagged only by binary CNN | Flagged only by three-class CNN | Net change in cells flagged as flood |
|---|---:|---:|---:|
| New flood | 6,547 | 2,059 | −4,488 |
| Permanent water | 1,988 | 4,950 | +2,962 |
| Dry land | 351,070 | 266,521 | −84,549 |

The three-class CNN lost more correct flood detections than it recovered. Colombia activation EMSR865 accounted for **3,473 of the 4,488 net additional misses**. Portugal activation EMSR864 accounted for **2,117 of the 2,962 net additional permanent-water false alarms**. Permanent-water false alarms rose in all eight activations. [Paired counts by activation](diagnosis.json)

## Flood and permanent-water score separation

The three-class CNN’s flood scores separated actual flooding from permanent water less effectively. The pooled flood-versus-permanent-water ROC AUC fell from **0.859 to 0.677**. Its median flood score fell from **0.648 to 0.344** on true flood cells and rose from **0.171 to 0.229** on permanent-water cells. The AUC measures the probability that a randomly chosen flood cell outranks a randomly chosen permanent-water cell, with ties receiving half credit. On the original validation floods, the pooled AUC also favored the binary CNN, **0.814 versus 0.723**. The gap widened in the external cohort. [ROC chart](flood_vs_permanent_water.png)

The binary CNN also had higher within-activation AUC in **six of the seven** external activations with both reference classes. Giving those activations equal weight, the average fell from **0.697 to 0.601**. These within-activation comparisons reduce the influence of which activations contribute the most cells. [By-activation AUC and reference counts](diagnosis.json)

| Diagnostic operating point | Average flood recall | Permanent-water false alarms |
|---|---:|---:|
| Binary CNN at frozen cutoff | 81.93% | 77.76% |
| Three-class CNN at frozen cutoff | 78.60% | 87.43% |
| Three-class CNN matched retrospectively to binary recall | 81.93% | 89.81% |
| Three-class CNN capped retrospectively at binary water false-alarm count | 69.33% | 77.76% |

At the same realized recall, the three-class CNN would raise more permanent-water false alarms. Capping those false alarms at the binary count would reduce the three-class CNN’s average recall to 69.33%. These retrospective cutoff checks characterize the score trade-off on the already-scored cohort. The original validation cutoffs remain the reference for model comparison. [Exact cutoffs, score distributions, and counts](diagnosis.json)

## What the three output scores show

The frozen three-class checkpoint reproduced the issued flood scores exactly. For **all 6,547 newly missed flood cells**, dry land had the highest score. The median dry-land score was **0.934** and the median new-flood score **0.038**. The permanent-water output scored highest on just **713 of 30,628** reference permanent-water cells (**2.3%**).

The binary flood map uses the new-flood cutoff even when another class scores higher. Of the **4,950** newly flagged permanent-water cells, the highest score was dry land for **3,727**, permanent water for **115**, and new flooding for **1,108**. The cutoff thus admitted **3,842** cells even though dry land or permanent water scored higher. [Class scores and highest-score counts](diagnosis.json)

## What the training setup suggests

Permanent water accounted for **4.2%** of labeled training cells, new flooding for **12.7%**, and dry land for **83.1%**. The unweighted cross-entropy component counted each labeled cell equally, the Dice component targeted flooding, and checkpoint selection used flood overlap. This gives a reason to test extra weight on permanent water and flooding while measuring both types of error. The class frequencies, probability output, and transfer to another reference publisher remain intertwined in this run. [Original training receipt](../../model/freeze.json)

From the `course_kuro_siwo` directory, run `python3 multiclass/weighted/diagnostic/diagnose.py` to reproduce the analysis and `python3 multiclass/weighted/diagnostic/plot_roc.py` to regenerate the ROC chart. The analysis verifies the issued score archive and reference fingerprints before measuring differences. It also loads the original checkpoint to examine individual class scores. [Analysis script](diagnose.py) · [Plot script](plot_roc.py)
