# Reproduce the satellite experiments

The [satellite README](README.md) has the small inference demo and Python setup. Full reproduction downloads public radar over HTTPS and can require several gigabytes of free disk space. Keep the two study directories together. The Kuro Siwo CNN imports the architecture used in the Sen1Floods11 pilot.

Use the activated environment and run the experiments in an isolated copy. Start the following block from `satellite/`.

```sh
project_run=$(mktemp -d)
cp -R course_flood_mapping course_kuro_siwo "$project_run/"
```

## 1. Sen1Floods11 water pilot

Acquire the versioned collection with the published hand-labeled masks. Refit both benchmark families and the CNN in empty directories. The evaluator reads the separate test labels.

```sh
cd "$project_run/course_flood_mapping"
python acquire_data.py
python baselines.py all --output "$project_run/sen-baselines"
python cnn.py --output "$project_run/sen-cnn"
python evaluate.py \
  --baseline-predictions "$project_run/sen-baselines/test_predictions.npz" \
  --cnn-predictions "$project_run/sen-cnn/predictions.npz" \
  --cnn-receipt "$project_run/sen-cnn/receipt.json" \
  --output "$project_run/sen-results"
```

## 2. Kuro Siwo paired radar and fresh recall evaluation

Rebuild the fitting data and the separate test reference from the pinned shard ranges and frozen sampling plan. The acquisition timestamp changes on a new run. Restore the archived receipt after verifying the regenerated files so the fresh cohort plan still refers to its original provenance record. Stop if the hash comparison fails. Exact files depend on the radar processing and package versions.

```sh
cd "$project_run/course_kuro_siwo"
cp data/receipt.json "$project_run/kuro-original-receipt.json"
python acquire.py sample
python - "$project_run/kuro-original-receipt.json" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

saved = Path(sys.argv[1])
original = json.loads(saved.read_text())
current = json.loads(Path('data/receipt.json').read_text())
for name, digest in original['files'].items():
    with (Path('data') / name).open('rb') as handle:
        assert hashlib.file_digest(handle, 'sha256').hexdigest() == digest, name
    assert current['files'][name] == digest, name
assert current['tiles'] == original['tiles'], 'tile provenance'
Path('data/receipt.json').write_bytes(saved.read_bytes())
PY
```

Repeat the paired CNN training from its seeded initialization and compare its checkpoint and loss history with the archived copies. Use the same hardware and package versions for byte-level comparison.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -u cnn.py --arm paired --threads 2 --output "$project_run/paired-rerun"
cmp "$project_run/paired-rerun/paired/history.csv" cnn/paired/history.csv
cmp "$project_run/paired-rerun/paired/checkpoint.pt" cnn/paired/checkpoint.pt
```

To rerun all six original benchmark arms, make a second copy of the Kuro Siwo working directory. The later stages use the original frozen comparators in the first copy.

```sh
cd "$project_run"
cp -R course_kuro_siwo kuro-original-rerun
cd kuro-original-rerun
mkdir "$project_run/saved-kuro-fits"
mv baselines cnn "$project_run/saved-kuro-fits/"
python baselines.py all
python cnn.py
python freeze_and_save.py gather
python evaluate.py
python freeze_and_save.py save
```

To rescore the fresh Kuro Siwo cohort, return to the first working copy and use the archived validation thresholds. The issue phase saves forecasts from radar. The score phase opens the separate reference.

```sh
cd "$project_run/course_kuro_siwo"
python recall/acquire_fresh.py sample
python recall/run.py issue
python recall/run.py score
python recall/demo/verify_paired_comparison.py
```

## 3. Unweighted three-class CNN and external GEOID-Flood cohort

The scoring command uses the archived three-class checkpoint and frozen Kuro Siwo thresholds. Use a separate `--output` for a clean training run. The first external acquisition packs radar and reference masks into separate files before issuance. The model issue phase reads only the radar.

```sh
cd "$project_run/course_kuro_siwo"
python multiclass/train.py --output "$project_run/three-class-refit"
mv multiclass/fresh_data/receipt.json "$project_run/geoid-first-reference.json"
mv multiclass/results/fresh/issue.json "$project_run/geoid-first-issue.json"
python multiclass/fresh_data/acquire_geoid.py inputs
python multiclass/fresh_data/acquire_geoid.py labels
python multiclass/fresh_data/acquire_geoid.py verify
python multiclass/compare.py issue
python multiclass/compare.py score
python multiclass/weighted/diagnostic/diagnose.py
```

Use the preserved `primary_cohort.json` decision. One activation was excluded based on possible geographic overlap, before the primary scoring run.

## 4. Class-weighted CNN and a different external GEOID-Flood cohort

The training command tries the six predefined combinations using Kuro Siwo validation only. The fresh evaluation uses the archived winner. Preserve the frozen roster and verified GEOID publisher index from the earlier stage. Move the old receipts in the working copy so the acquisition and issue commands can create a new chain. The labels command requires a forecast issue receipt with matching file hashes before it opens the fresh reference masks.

```sh
cd "$project_run/course_kuro_siwo"
python multiclass/weighted/train_weighted.py --output "$project_run/weighted-refit"
mv multiclass/weighted/fresh_data/radar_receipt.json "$project_run/geoid-weighted-radar.json"
mv multiclass/weighted/fresh_data/receipt.json "$project_run/geoid-weighted-reference.json"
mv multiclass/weighted/results/issue.json "$project_run/geoid-weighted-issue.json"
python multiclass/weighted/fresh_data/acquire_geoid.py inputs
python multiclass/weighted/evaluate.py issue
python multiclass/weighted/fresh_data/acquire_geoid.py labels
python multiclass/weighted/evaluate.py score
```

The study reports link to the original score tables and receipts. The public GEOID index and catalogues retain the exact publisher revision. Bulk imagery and prediction archives are regenerated by the commands above.
