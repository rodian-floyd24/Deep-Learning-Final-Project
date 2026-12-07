# Independent GEOID-Flood evaluation data

This cohort includes **288 paired radar crops across nine held-out flood activations** dated January 10 to March 31, 2026. It uses the GEOID-Flood v1.1 held-out tree pinned to `5952ee373f64fdb2a8f45705d78e78d44a62afcd`. The activations are separate from the Kuro Siwo development, validation and earlier test cohorts. The study estimates performance on the sampled radar crops from each held-out activation. [GEOID-Flood dataset and class definitions](https://huggingface.co/datasets/links-ads/geoid-flood) · [Dataset paper](https://arxiv.org/abs/2608.02315)

`roster.json` freezes the selection from publisher metadata, before decoding labels or running models. It chooses up to two published 1024 × 1024 source tiles per activation by a stable hash, preferring distinct areas of interest. It records the event date, acquisition timestamps and publisher member checksums. From each source tile, the centered 896 × 896 region yields sixteen non-overlapping 224 × 224 native crops. A crop requires modeled radar support. The sample contains 32 crops per activation.

The published VV and VH Sentinel-1 GRD inputs are linear sigma0 at 10 m in an event UTM grid. We verify the common grid, band identities and chronology. The same Kuro Siwo operators process both sources. Each pair is converted to decibels and averaged over the common valid 2 × 2 radar pixels, producing four 112 × 112 channels ordered as pre VV, pre VH, post VV, and post VH. The pooled reference uses a strict majority with at least two paired-radar-supported labeled pixels. GEOID annotation code 255, ties and insufficient valid coverage become −1. The remaining classes are dry background (0), permanent water (1), and new flooding (2).

The publisher processing and reference delineations introduce a cross-dataset shift. The comparison uses the same external observations and labels for every model and retains the Kuro Siwo validation thresholds. A bounding-box check against 726 previous tiles identifies one Greek source tile with possible terrain overlap. It belongs to a different flood, and the external SAR acquisition window starts in June 2024, after the original Kuro window ended in September 2022. [Data integrity and geographic check](qa.json)

## Reproduce

Check this sealed cohort from `course_kuro_siwo` with `python3 multiclass/fresh_data/acquire_geoid.py verify`. To rebuild in a separate project copy, keep the pinned publisher shard index and tile catalogue and run the script with `plan`, `inputs`, `labels`, and `verify` in that order. Use Rasterio and NumPy. The downloader reads exact byte ranges and verifies the publisher's SHA-256 digest for every member. [Frozen sample roster](roster.json) · [Packed file fingerprints](receipt.json)

GEOID-Flood compilation and labels are under CC BY 4.0. Contains modified Copernicus Sentinel-1 data and Copernicus Emergency Management Service Rapid Mapping products, © European Union.
