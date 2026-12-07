# Kuro Siwo recall follow-up

The original Kuro Siwo comparison ranked six fitted models by new-flood overlap. Paired spatial boosting led that ranking. Its original cutoff caught fewer flood pixels than the after-only fit, which made it hard to tell how much of the improvement came from mapping flooding and how much came from flagging fewer pixels. This follow-up uses a common recall target on validation floods and tests the resulting cutoffs on new floods.

## Benchmark and validation

We kept the six fitted models from the original comparison, with logistic regression, spatial boosting and a compact CNN each using either after-only radar or before-and-after radar. The target was **80% mean recall across validation floods** with labeled new flooding. For each model, the chosen cutoff was the highest observed score that reached 80%, counting exact ties as flood. This flags the fewest cells among the cutoffs that qualify. The cutoff, model hashes, and validation error counts were saved before the new evaluation. One of the six original validation events had no new-flood labels in its sampled tiles, so five events enter the recall average. The sixth event still contributes to validation false-alarm counts.

The new evaluation uses activation IDs held out in their entirety from the original training, validation and test cohorts. Earlier Australia data are used to explain the original error pattern. Within each new event, the evaluation scores a bounded sample of paired tiles on the shared 112×112 working grid. All six models score the same supported pixels. [Protocol](protocol.json) · [Validation cutoff record](validation_freeze.json) · [Sampling plan](data/plan.json)

## What counts as a miss or false alarm

- **Missed flooding** counts reference new-flood cells that the model marked as background. The rate uses all labeled new-flood cells as its denominator.
- **Land false alarms** count reference land cells predicted as flood. The rate uses all labeled land cells.
- **Permanent-water false alarms** count reference permanent-water cells predicted as flood. The rate uses all labeled permanent-water cells.
- **Mean flood recall and IoU** give each event containing reference flood equal weight. Pooled error rates count every valid reference cell of their respective class equally.

The 80% figure is the validation operating target. The fresh figures are realized recall at the frozen cutoffs.

## Results on 15 fresh floods

**Spatial boosting with both radar dates had the highest mean flood overlap (40.1%) and the lowest false-alarm rates on land (10.9%) and permanent water (43.6%). After-only boosting caught the most flooding.** The CNN had lower overlap than both traditional benchmarks with either radar input.

The comparison covers **234 sampled tiles across 15 completely held-out activations**. Each model reached **80.00–80.03%** mean recall on validation. On the fresh sample, all six exceeded 80% mean recall, and four also reached 80% in every flood.

| Model | Radar input | Mean flood recall | Mean IoU | Missed flood cells | Land false alarms | Permanent-water false alarms |
|---|---|---:|---:|---:|---:|---:|
| Logistic regression | After only | 96.2% | 27.9% | 7,016 (2.8%) | 420,239 (17.5%) | 83,659 (90.7%) |
| Logistic regression | Before and after | 94.6% | 32.6% | 15,139 (6.0%) | 405,088 (16.9%) | 41,907 (45.4%) |
| Spatial boosting | After only | 98.0% | 37.0% | 3,091 (1.2%) | 277,789 (11.6%) | 67,625 (73.3%) |
| Spatial boosting | Before and after | 95.2% | 40.1% | 21,354 (8.4%) | 261,487 (10.9%) | 40,214 (43.6%) |
| CNN | After only | 96.5% | 18.3% | 6,134 (2.4%) | 731,312 (30.4%) | 71,737 (77.8%) |
| CNN | Before and after | 95.8% | 13.7% | 19,831 (7.8%) | 1,149,308 (47.8%) | 59,452 (64.4%) |

The two mean columns give each event equal weight. The three error columns pool cells, using their respective reference totals of **252,913 new-flood cells**, **2,402,429 land cells** and **92,246 permanent-water cells**. The dashed line in the chart marks the 80% validation target. [Comparison chart](results/comparison.png) · [Full metrics](results/comparison.csv) · [Event-level results](results/test_by_event.csv)

Adding the before image reduced permanent-water false alarms in all three model families. With boosting, it removed **27,411 permanent-water false alarms** and **16,302 land false alarms**, while missing **18,263 additional flood cells**. With the CNN, it added **417,996 land false alarms** and lowered mean overlap from **18.3% to 13.7%**.

**Peru was the only fresh event below 80% recall for paired boosting (73.7%) and paired CNN (75.6%).** After-only boosting found 99.97% of reference flooding there. Peru contributed 17,217 of the 18,263 additional misses for paired boosting. High average recall still left substantial misses in an individual event.

The fresh cutoffs were carried over from validation. The models achieved different recall levels on the fresh sample, so these false-alarm rates describe how the frozen cutoffs transferred. The study uses sampled tiles per held-out event. It does not estimate pixel coverage for the entire flood footprint. Independent checks reconciled the per-event and pooled counts and verified the cutoff, prediction and label fingerprints. [Forecast issue receipt](results/fresh_issue.json) · [Machine-readable results](results/summary.json)

## Why Australia prompted the follow-up

On the 14 original Burketown test tiles, paired boosting reduced land false alarms by **7,111 cells** and permanent-water false alarms by **1,279**. It also missed **35,981 more flood cells**. Recall fell from **78.0% to 22.6%** and IoU from **62.4% to 20.1%**. Paired recall fell on every sampled tile, so the result was broader than a single unusual tile.

All 14 tiles share the same before and after acquisition dates, 168 days apart. The event offers no shorter-gap image pair to test whether the timing contributed to the missed flooding. Burketown explains the earlier test. [Verified Australia diagnostic](australia/README.md) · [Tile-level recall](australia/burketown_tile_recall.png)

## Course rubric

This satellite segmentation experiment supports **Benchmark Model (§3)** and **Deep Learning Model Development (§4b, §4d)** by comparing the CNN with conventional baselines on the same held-out floods. The error counts and Burketown example support **Error analysis and interpretation**, the eighth suggested slide topic under **Final Presentation (§5)**.

## Reproduce

Follow the [reproduction guide](../../REPRODUCE.md) to acquire the fresh radar and regenerate the results in an isolated copy. The issue phase reads only the fresh radar archive and locks the predictions before scoring opens the withheld reference masks.

```sh
python3 recall/run.py calibrate
python3 recall/run.py issue
python3 recall/run.py score
```
