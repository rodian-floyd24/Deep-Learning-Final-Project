# Water mapping from satellite radar

A radar scene is an example of a data source where the pattern around each pixel can matter. We compared a convolutional neural network (CNN) with three conventional methods to see whether that spatial information improved maps on entirely new flood events.

## Data and task

We acquired all 446 paired, hand-labeled Sentinel-1 and water-mask tiles from the public Sen1Floods11 v1.1 release. The radar input is a two-band GeoTIFF with VV then VH backscatter in decibels. Each supervised example pairs those image channels with water, land, and ignored pixels. The water class includes permanent surface water. The radar scene must already be available for inference. [Dataset documentation](https://github.com/cloudtostreet/Sen1Floods11/blob/master/docs/README.md) · [Dataset paper](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.pdf)

We averaged the two radar channels in 4×4 blocks of native pixels and assigned the majority observed label to each block. A block needs at least eight valid source cells. Ties and blocks with too few labeled cells are ignored. All four methods work on the same 128×128 grid. The working grid is roughly 40 m against the source’s nominal 10 m. Narrow water features can be lost at this coarser scale.

| Split | Tiles | Whole events |
| --- | ---: | --- |
| Training | 237 | India, Mekong, Nigeria, Pakistan, Paraguay, Somalia |
| Validation | 83 | Ghana, Spain |
| Test | 126 | Bolivia, Sri Lanka, USA |

No flood event appears in two splits. The holdout labels are stored separately. The trained model artifacts, thresholds, and issued forecasts are fingerprinted before common scoring. The primary metric is water intersection over union (IoU), the number of pixels both the reference and the model mark as water divided by the number either marks as water. We pool pixels within an event, then count each event equally across the three test events. [Prespecified comparison](protocol.json)

## What we compared

| Model | What it sees |
| --- | --- |
| VH Otsu | Each tile’s VH values. The dark side of the unsupervised threshold is assigned to water. |
| Pixel logistic regression | VV and VH at the pixel being classified. |
| Spatial gradient boosting | VV, VH, their dB difference, and local means and standard deviations at three neighborhood sizes. |
| Compact CNN | Learned filters over neighborhoods of both radar channels. The encoder combines progressively wider context. The decoder and skip connections return one water score per pixel. |

The CNN follows the course examples of multi-channel filters, padding, stride, and pooling (Toby Wade, *Convolutional Neural Networks*, slides 2–5, 9 and 12–19). It applies those operations to a map where neighboring cells provide evidence about water extent. The spatial tree is a stronger comparison for that question than a model whose only input is an isolated pixel. We chose supervised thresholds and the CNN checkpoint using Ghana and Spain. The 30,308-parameter CNN used two skip connections, ReLU, AdamW, and random flips of the paired image and mask. The loss combines binary cross-entropy with a soft overlap term to account for the smaller water class. The selected checkpoint came after eight passes through training. Its equal-event validation IoU was 60.8% at a water-score cutoff of 0.50.

## Held-out results

| Model | Bolivia | Sri Lanka | USA | Equal-event mean | Pooled pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| VH Otsu | 45.7% | 22.2% | 10.6% | 26.2% | 17.5% |
| Pixel logistic regression | **73.2%** | **63.7%** | 34.0% | **57.0%** | **50.6%** |
| Spatial gradient boosting | 54.9% | 50.5% | **38.2%** | 47.9% | 45.5% |
| Compact CNN | 67.8% | 40.4% | 27.1% | 45.1% | 37.1% |

**Start with logistic regression for this radar product.** It led on the prespecified mean and on two of three events. The CNN scored 11.9 percentage points lower on the mean despite leading the validation comparison. It beat automatic thresholding on every held-out event. A threshold-only comparison would have missed how well a trained pixel baseline transferred.

**The U.S. event is a specific case where added complexity helped.** Spatial boosting reached 38.2% water IoU versus 34.0% for logistic regression. On 69 tiles it flagged 13,458 fewer reference land pixels as water and missed 325 more reference water pixels. This is an event-specific reduction in false alarms and the absolute overlap is still modest. The CNN trailed logistic regression across all three test events. The single training run and three event holdouts support this pilot comparison.

[Event chart](results/water_iou_by_event.png) · [Exact scores and confusion counts](results/test_scores.csv) · [Scoring receipt](results/test_summary.json)

## Run a model on a new radar tile

Use a georeferenced 512×512, two-band Sentinel-1 GRD tile with VV then VH in dB and the same input preprocessing used by the benchmark. The command writes a 128×128 GeoTIFF with the same ground footprint. For the learned models, the first band is the water score and the second is the water mask. The threshold method writes just the mask. Mask values are 1 for water and 0 for land. Unsupported cells are marked as no data.

```sh
python3 predict.py --model logistic --input /path/to/sentinel1_tile.tif --output /path/to/water_map.tif
```

Run from this directory. The other model names are `spatial_tree`, `cnn`, and `otsu`. Use these files as experimental surface-water maps for review. Estimating newly flooded area also calls for a pre-event water reference. The claim-payment study answers a separate question and has no paired property-level radar labels for this model.

The inference command reproduced the frozen predictions and source coordinates for the U.S. example. [CNN weights](cnn/checkpoint.pt) · [Conventional model artifacts](baselines/models.joblib)

## Reproduce

Run these commands in an isolated copy using the [reproduction guide](../REPRODUCE.md).

Use Python 3.12 and the [dependencies](../requirements.txt). The first command downloads about 732 MB of original tiles, checks their published checksums, and saves the compact model input and withheld labels. Use the fresh output directories in the guide.

```sh
python3 acquire_data.py
python3 baselines.py all
python3 cnn.py
python3 evaluate.py
```
