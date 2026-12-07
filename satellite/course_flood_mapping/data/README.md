# Sentinel-1 radar and hand-labeled water masks

The project uses all **446** paired Sentinel-1 radar and hand-labeled water GeoTIFFs in the publisher’s Sen1Floods11 v1.1 bucket. The radar contains two co-registered bands in VV, VH order and decibels. The labels mark visible surface water, including permanent water, on the satellite scene. The original project’s target is the payment on a claim. This dataset supports a separate water-mapping task. [Dataset and paper citation](https://github.com/cloudtostreet/Sen1Floods11) · [Bucket directory guide](https://github.com/cloudtostreet/Sen1Floods11/blob/master/docs/README.md)

## Split by event

| Phase | Complete events | Tiles |
| --- | --- | ---: |
| Train | India, Mekong, Nigeria, Pakistan, Paraguay, Somalia | 237 |
| Validation | Ghana, Spain | 83 |
| Test | Bolivia, Sri-Lanka, USA | 126 |

The event roster was frozen from public filenames before analyzing label distributions. The publisher’s regular split is chip-based. This study uses all tiles of an event in only one phase. It follows the publisher in holding out Bolivia geographically and also holds out USA and Sri-Lanka. The event labels are the publisher’s names. The Mekong GeoTIFFs correspond to the event listed as Cambodia in the publisher’s event metadata. [Event-roster freeze](protocol.json)

## Reproduce and use

Run `python3 acquire_data.py` from the project after installing Python dependencies, including Rasterio, NumPy and Requests. Downloaded TIFFs go under `raw/`. Each object is fetched by its versioned GCS URL and checked against the publisher’s MD5 and file size. The receipt also stores the SHA-256 digests and CRS/alignment metadata. Reruns reuse verified local files.

The 512×512 source grid has nominal 10 m spacing. The comparison uses 128×128 cells with the same spatial footprint and about 40 m spacing. Every 4×4 cell averages the source dB separately in each band using radar pixels observed in both bands. At least eight such pixels are required. A label uses the strict water/land majority among the overlapping valid hand labels if at least eight pixels contribute. Ties and insufficient support are ignored. Native TIFFs are preserved. The pooled output is designed for this comparison at its coarser scale.

| File | Contents |
| --- | --- |
| `tiles.npz` | `x` (446×2×128×128 float32), `y` (446×128×128 int8), and aligned `event`, `tile_id`, `split` string arrays. Both radar bands are NaN for insufficient shared support. Labels are -1 for ignored, 0 for land, and 1 for water. The test masks in this file are all -1 placeholders. |
| `test_labels.npz` | `y` and `tile_id` for the 126 test tiles only. This file supplies the ground truth after models and thresholds freeze. |
| `index.csv` | Tile-to-event mapping and original GeoTIFF paths. |
| `receipt.json` | Pinned GCS generation links, object-level digests, CRS, transforms and packed-array digests. |
| `event_metadata.geojson` | Publisher’s country names, radar and optical collection dates and event metadata. |

The study uses hand labels. The public dataset also includes weak labels and permanent-water reference rasters that were excluded here.
