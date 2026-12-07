# Kuro Siwo data preparation

This is a compact pilot on the labelled Sentinel-1 ground range detected (GRD) part of Kuro Siwo. The publisher provides co-registered before and after scenes, per-pixel labels and a valid-pixel mask. The reference land, permanent-water and flood classes are 0, 1 and 2. Native mask value 3 denotes unlabeled data. Invalid and unresolved working-grid cells receive −1. [Dataset card](https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset) · [Dataset paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/43612b0662cb6a4986edf859fd6ebafe-Paper-Datasets_and_Benchmarks_Track.pdf)

## Held-out floods and sampling

The model splits follow the authors’ pinned `RandomEvents` activation lists. The `train_GRD` and `test_GRD` archive folders each contain some activation IDs that also appear in the other folder. We inspect activation metadata inside the archives and assign each selected tile to its activation’s published split. The test sample covers all ten official test activations. We located six of the seven validation activations using bounded archive ranges. Twelve training activations were selected using geographic round-robin over the metadata. [Publisher’s split configuration](https://github.com/Orion-AI-Lab/KuroSiwo/blob/4347ed173c4e48f5a9d578bb5fe8453706b08e5e/configs/train/data_config.json)

Each published GRD archive is too large to cache on this workstation. We use bounded HTTP byte ranges and validate the returned byte count, Content-Range, TAR header checksum and expected array shape. The acquisition pins the published dataset revision and archives. Metadata discovery comes first and excludes the publisher’s label-derived water and flood fractions. The sample plan caps tiles per activation, takes up to two separated TAR windows per activation and orders eligible tiles by a stable hash of unique grid IDs. Decisions use source dates, event names and identifiers. The results estimate performance on this bounded event-stratified sample.

The resulting archive contains **286 training tiles across 12 floods**, **66 validation tiles across six floods**, and **140 test tiles across all ten official test floods**. The fixed windows yielded 22 training tiles from activation 502 (Ireland) and six validation tiles from activation 559 (Madagascar). The other sampled activations reached their caps. [Sample plan](sample_plan.json) · [Integrity and split check](qa.json)

## Paired grid

For each tile we use VV and VH from the latest offered image dated strictly before the flood day, then VV and VH from the event image on or after that day. Every model uses the same pixels where both images have finite positive support and the publisher reports valid labels. The conversion is `10 × log10(linear power)`. Averaging dB values in aligned 2×2 native blocks produces a 112×112 working grid. A working cell requires at least two source pixels with common radar support. Reference labels also require at least two supported, annotated source pixels and a strict majority class. [Acquisition and pooling code](../acquire.py)

`tiles.npz` contains radar, tile IDs, activation IDs, split names and development labels. Its test label rows contain −1. The separate `test_labels.npz` preserves the test labels and tile IDs so the evaluator can align them after model freezes. The manifest `receipt.json` records the archive path and byte location, original georeferenced footprint, radar acquisition dates and file hashes.

## Reproduce from this folder’s parent

```sh
python3 acquire.py probe
python3 find_events.py
python3 plan_sample.py
python3 acquire.py sample
```

The official pinned configuration is stored as `official_data_config.json`. Reproduce the files in a fresh output directory when comparing acquisition receipts.
