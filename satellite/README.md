# Satellite radar and flood mapping

The Florida NFIP study asked how much a claim would pay. This part asks **where a flood added water**. Before-and-after Sentinel-1 radar supplies both a spatial signal and a way to distinguish existing water from new flooding. A convolutional encoder–decoder (a compact U-Net) can learn from neighboring pixels and produce a map. Spatial gradient boosting is the benchmark because it also sees local radar features.

| Step | Question | What the study found |
| --- | --- | --- |
| [1. Water-mapping pilot](course_flood_mapping/README.md) | Can a CNN map water from a post-event image? | On Sen1Floods11, logistic regression led the three held-out events with 57.0% mean water IoU. The CNN reached 45.1%. This pilot included permanent water in the target. |
| [2. Paired radar on Kuro Siwo](course_kuro_siwo/README.md) | Does a pre-flood image help identify **new** flooding? | All three model families improved mean flood IoU with both dates on the ten held-out activations. Paired boosting led at 61.0%. The paired binary CNN reached 46.2%. |
| [3. Recall and map errors](course_kuro_siwo/recall/README.md) | How many flood pixels do models miss at cutoffs chosen to reach 80% mean validation recall? | On 15 unused Kuro Siwo activations, paired boosting achieved 40.1% mean IoU and the paired CNN achieved 13.7%. The [Australia diagnosis](course_kuro_siwo/recall/australia/README.md) and [France/Peru comparison](course_kuro_siwo/recall/demo/README.md) show where errors occurred. |
| [4. Three-class CNN on GEOID-Flood](course_kuro_siwo/multiclass/README.md) | Does supervising dry land, permanent water, and new flooding improve transfer? | On the eight-activation primary cohort, mean flood IoU rose from 15.47% to 16.50% compared with the binary CNN. The three-class model missed more flood pixels and raised more permanent-water false alarms. Paired boosting achieved 37.10%. |
| [5. Class-weighted CNN on fresh GEOID-Flood activations](course_kuro_siwo/multiclass/weighted/README.md) | Does class weighting reduce those errors on a fresh cohort? | Mean flood IoU rose from 3.47% for the unweighted CNN to 6.14% for the weighted CNN. Weighting cut both kinds of false alarms with nearly unchanged mean recall. Paired boosting led at 15.13%. |

IoU divides correctly identified flood pixels by the number marked as flooded on either the prediction or reference map. Flood IoU and recall are averaged across evaluated activations containing reference flooding. The tables also report pooled error counts by reference class. Whole activations were held out, with results measured over sampled tiles or crops. Each row above has its own cohort or evaluation rule.

**Use the saved model.** Paired spatial boosting is the archived benchmark winner for this input pipeline. The France/Peru demo runs it alongside the paired binary CNN using their frozen Kuro Siwo validation cutoffs. Set up the Python environment from this folder, then use the included radar tiles.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd course_kuro_siwo
python predict.py --recall-study paired-comparison \
  --pre recall/demo/native/france_before_vv_vh.tif \
  --post recall/demo/native/france_after_vv_vh.tif \
  --output /tmp/project-france-flood.tif
```

Use the corresponding `peru_before_vv_vh.tif` and `peru_after_vv_vh.tif` for Peru. The predictor expects aligned 224 × 224 linear-power radar tiles, with VV in band 1 and VH in band 2. It produces a georeferenced 112 × 112 grid with a score and a binary mask for each model. [Output bands and map panels](course_kuro_siwo/recall/demo/README.md) · [Saved winner and input contract](course_kuro_siwo/best_model/manifest.json)

**Training evidence.** The paired CNN’s ten-epoch training loss fell from 0.7132 to 0.2977. The highest validation IoU selected epoch 8. A CPU rerun under PyTorch 2.2.2 reproduced the checkpoint, full epoch history, test prediction array, and training receipts byte for byte. The CNN directories retain the saved weights and epoch scores for the other architectures. [Paired CNN training code](course_kuro_siwo/cnn.py) · [Epoch history](course_kuro_siwo/cnn/paired/history.csv) · [Reproduction receipt](course_kuro_siwo/results/paired_training_reproduction.json)

**Data and attribution.** Public bulk radar and reference datasets are fetched by the study scripts. This archive preserves sample rosters, publisher revisions, checksums, and derived result summaries. The France/Peru source tiles and derived maps use Kuro Siwo by Bountos et al. and Orion AI Lab (CC BY 4.0), based on Sentinel-1 radar. GEOID-Flood compilation and labels are CC BY 4.0. Contains modified Copernicus Sentinel-1 data and Copernicus Emergency Management Service Rapid Mapping products, © European Union. [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) · [Kuro Siwo](https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset) · [GEOID-Flood](https://huggingface.co/datasets/links-ads/geoid-flood)

[Reproduction guide](REPRODUCE.md)
