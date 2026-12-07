# Fresh whole-flood evaluation cohort

The data are drawn from the main GEOID-Flood v1.1 catalogue at revision `5952ee373f64fdb2a8f45705d78e78d44a62afcd`. These paired radar images and three-class references are independent of the Kuro Siwo data used to fit and tune the models. The publisher's own train, validation, and test labels describe its archive. Every selected activation in this cohort serves only as test data for this project. [GEOID-Flood dataset and classes](https://huggingface.co/datasets/links-ads/geoid-flood) · [Dataset paper](https://arxiv.org/abs/2608.02315)

The metadata plan excludes every earlier Kuro Siwo and GEOID evaluation activation and screens for overlap against their geographic footprints. It prefers the newest remaining activations and groups possible regional episodes using a seven-day, 750 km separation screen. Each retained event has two source tiles selected using a fixed hash, with preference for distinct areas of interest. Twelve nonoverlapping spatial crops per source tile are selected on a fixed grid. A crop needs some common valid radar support. This test holds out every selected flood activation and scores a bounded spatial sample of each. [Frozen roster](roster.json)

The final cohort has **192 radar crops with 24 per activation**. Its events run from September 2025 through January 2026.

| Activation | Region | Flood dates for sampled areas |
|---|---|---|
| EMSR843 | Italy | September 22, 2025 |
| EMSR844 | Viet Nam | October 8, 2025 |
| EMSR845 | Mexico | October 10–12, 2025 |
| EMSR848 | Viet Nam | October 27–29, 2025 |
| EMSR850 | Albania | November 18, 2025 |
| EMSR851 | Sri Lanka | November 30, 2025 |
| EMSR853 | Bolivia | December 13, 2025 |
| EMSR856 | Albania and Montenegro | January 6, 2026 |

The radar stage retrieves each exact publisher byte range and validates its SHA-256, VV/VH bands, product timestamp, and shared 10 m grid. It verifies the actual projected radar footprints against all earlier Kuro and GEOID samples. Native linear sigma0 is converted to dB and averaged on paired 2 × 2 support. Output follows the original model-grid contract, with 112 × 112 cells and channels pre VV/VH, post VV/VH. [Radar receipt](radar_receipt.json) · [Footprint check](qa.json)

The reference stage requires a forecast issue receipt that matches the immutable radar archive, roster, and actual forecast file. It opens reference masks only after that check. Labels use the strict 2 × 2 majority over jointly supported native labels and preserve dry land, permanent water, and new flooding as classes 0, 1, and 2. The class 255 source mask, radar gaps, and ties are ignored. [Reference receipt](receipt.json)

The sampled crops contain positive reference flood cells in seven of the eight activations. The Italy activation (EMSR843) contributes to false-alarm counts. Bolivia accounts for 15,313 of the 22,643 reference flood cells, which matters when comparing pooled errors with equal-activation averages.

## Reproduce

From the project root, use the original segmentation environment with NumPy, PyArrow, Requests, and Rasterio. The main catalogue and previous index must point to the same pinned publisher revision. The commands to rebuild or score against the immutable released data are documented in the experiment report.

```sh
python3 multiclass/weighted/fresh_data/acquire_geoid.py plan
python3 multiclass/weighted/fresh_data/acquire_geoid.py inputs
python3 multiclass/weighted/evaluate.py issue
python3 multiclass/weighted/fresh_data/acquire_geoid.py labels
python3 multiclass/weighted/evaluate.py score
```

GEOID-Flood compilation and labels are CC BY 4.0. Contains modified Copernicus Sentinel-1 and Copernicus Emergency Management Service Rapid Mapping products, © European Union.
