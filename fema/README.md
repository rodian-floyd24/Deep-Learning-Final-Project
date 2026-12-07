# Florida NFIP claim severity

The first part of the project asked how much NFIP pays on a Florida building claim with a **positive observed building payment**. The target is the published building payment in 2025 dollars. The study compared conventional regression models with a dense neural network, then tested whether weather information available by a historical intake cutoff could improve estimates on new loss periods or storms.

## 1. Prepare and audit the claims

The cohort came from OpenFEMA's redacted NFIP claims. The training set contains **98,832** claims from 2000–2018, validation contains **7,805** from 2019–2020, and the 2021–2023 test has **46,414**. Preprocessing learns from training data. The integrity audit found that occupancy codes 11–19 appeared in **31,742 test records** and zero development records. The revised pipeline maps legacy and newer codes to documented shared occupancy groups and fixes the encoding for unsupported categories. The revised design has **115 neural columns and 108 classical columns**. The report also accounts for the 58,059 records with missing building payments in the training-period universe and includes eight buildings aged 120 years or older in the appropriate plot category.

[Data and exploratory analysis](reports/section_1_report.md) · [Integrity correction audit](reports/integrity_correction_audit.md) · [Occupancy crosswalk](tables/occupancy_code_crosswalk.csv) · [Verification checks](tables/verification.json)

## 2. Review prior work and set benchmarks

The literature review connects insurance severity models, neural corrections to generalized linear models, and the performance of trees and neural networks on structured data. The project compared a constant, ordinary least squares (OLS), ridge regression, a log-link Gamma GLM, and histogram gradient boosting on the same validation claims. Gamma had the lowest validation RMSE, at **$66,510**.

[Literature review](section3/runs/benchmark_01/verification/audited_section2.md) · [Conventional benchmark report](section3/runs/benchmark_01/section_3_benchmark_model.md) · [Validation comparison](section3/runs/benchmark_01/results/family_comparison.csv)

## 3. Train and freeze a dense neural network

The PyTorch training script fitted eight candidate configurations using the released training matrix. The selected multilayer perceptron (MLP) has architecture **115 → 10 → 10 → 1**, with the selected checkpoint at epoch 1. It produced a single building-payment estimate. The archive includes the frozen weights, candidate checkpoints, learning curves and seeds. Validation selected the model before final scoring.

| Model | Validation RMSE | Test RMSE | Test MAE | Share of test dollars predicted |
| --- | ---: | ---: | ---: | ---: |
| OLS | $75,872 | **$256,381** | $92,577 | 35.77% |
| Gamma GLM | **$66,510** | $260,815 | **$92,313** | 41.07% |
| MLP | $67,366 | $262,719 | $92,415 | 41.63% |

The 46,414 Florida test claims totaled **$5.50B**. All three models substantially underestimated the total. The highest payment band contained **3.28%** of test claims and contributed **89.05%** of the MLP's squared error. A maturity-screened 2024 comparison again favored OLS on RMSE.

[Neural model report](section4/runs/neural_01/section_4_neural_model.md) · [Training log](section4/runs/neural_01/learning_history.csv) · [Frozen weights](section4/runs/neural_01/winner.pt) · [Final scores](section4/runs/neural_01/final/final_scores.csv) · [2024 check](section4_prospective/README.md#does-the-florida-ranking-hold-across-loss-years)

## 4. Test whether intake information can improve severity estimates

The no-rain hybrid starts with the Gamma GLM and learns a neural correction from claim predictors. It became the default comparator for the weather follow-ups. These experiments use different cohorts and answer distinct questions. Historical advisories and radar observations were screened against conservative cutoffs based on the available opening date. A public extract can contain property details revised after intake.

| Experiment | Finding | Evidence |
| --- | --- | --- |
| Gamma plus a neural correction | Validation RMSE fell from $66,510 to $66,332. A shrunk log-linear correction reached $66,374 on the same 7,805 claims. | [Validation results](section4_followup/results/primary_validation_scores.csv) |
| 24- and 72-hour rainfall with release-time checks | On the 62,762 common cases in the 2024 period, adding rainfall slightly worsened the no-rain hybrid's RMSE of $165,962. | [Fresh-period scores](section4_rainfall/comparison/fresh_metrics.csv) |
| Large-claim uplift and targeting | The first rule narrowed the gap on the 312-claim 2025 panel while increasing RMSE. The next analysis kept 2025 out of tuning and used it to diagnose 55 false positives and six missed large claims. The 466-claim 2026 check missed the joint objective. | [First uplift](section4_large_claims/comparison/portfolio.csv) · [Diagnosis](section4_targeting/diagnosis/groups_2025.csv) · [Fresh check](section4_targeting/comparison/portfolio.csv) |
| Weather text and radar near claim intake | The pilot fitted text and radar branches. In the 12-storm comparison, the selected text-only, radar-only and combined corrections returned the no-rain predictions. | [Pilot training](section4_multimodal/demo/training_history.csv) · [Whole-storm scores](section4_storm_modalities/comparison/summary.csv) |
| Diagnose the storm dollar gap | In the 12-storm assessment the no-rain hybrid predicted **$5.65B** against **$12.22B** observed. The decomposition identifies the storms and observed payment bands driving the error. | [Storm contributions](section4_storm_gap/diagnosis/by_storm.csv) · [Payment bands](section4_storm_gap/diagnosis/payment_bands.csv) · [Adjustments](section4_storm_gap/evaluation/summary.csv) |
| Test a six-foot surge forecast trigger | A frozen **13.77%** increase helped Ida. It worsened the dollar gap and both RMSE measures when Ida was excluded and Beryl and Ophelia were combined. Ida provided 97.8% of triggered records in that three-storm extension. | [Initial surge experiment](section4_storm_surge/evaluation/summary.csv) · [Three-storm extension](section4_surge_extension/evaluation/scores.csv) |
| Test better targeting on seven held-out storms | The intake rule narrowed the dollar gap by **$19.02M** and lowered claim-weighted RMSE by **$43**. Giving storms equal weight raised RMSE by **$159**. The rule missed the joint success criterion. The study kept 2025 outside tuning. | [Frozen rule results](section4_surge_gate/evaluation/scores.csv) |
| Check an additional event and design a prospective intake study | The new event had no qualifying six-foot forecasts. The combined eight-storm sensitivity again found higher storm-weighted RMSE. The prospective capture program was exercised with simulated input, with zero real intake records in its study ledger. | [Extension and intake protocol](section4_prospective/README.md) |

Claim-weighted RMSE gives every claim equal weight. Storm-weighted RMSE first averages squared errors within each storm, then gives each storm's mean squared error equal weight before taking the square root. Baseline predictions are the default for the storm workflow under the joint evaluation criterion. The public claims study measures conditional severity. An insured property's recurring claims, policy exposure and live reserve needs require other inputs.

## Reproduce the workflow

Run the commands from this directory in an isolated Python 3.12 environment. The archived reports document the original runs. The repository includes aggregate outputs and saved model weights. Frozen claim extracts, row-level predictions and the private intake ledger stay local. Frozen JSON receipts preserve the original bytes, including historical local path fields. Those paths provide provenance for the original run. The commands below accept paths in your environment. The model archives are trusted project artifacts and should be loaded in the pinned environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -r section3/runs/benchmark_01/requirements.txt 'torch==2.2.2'
```

For a new extraction, run the acquisition command first in a scratch copy so generated artifacts remain separate. OpenFEMA's live data can change. [OpenFEMA dataset and field dictionary](https://www.fema.gov/openfema-data-page/nfip-redacted-claims-v3) · [BLS CPI-U All Items](https://data.bls.gov/timeseries/CUUR0000SA0)

```sh
python -m src.acquire
python -m src.pipeline --cached
```

For the original benchmark, use the verified modeling release with SHA-256 `6c77c73be7fdbf45a03d6ea038aba641bb1a20399682ef3f61c2d6f234237dc1`. Set `RELEASE_ROOT`, `RELEASE_ARCHIVE` and `RELEASE_RECEIPT` to the original verified extraction, ZIP and verification receipt. The benchmarking program checks that binding before model fitting. The archived literature review matches its expected hash. The original run also validates instructor materials and original project documents listed in the reference manifest. Restore those original files at the listed relative paths in a scratch copy, including the original Section 1 report and Section 3 brief. Use fresh output paths for each run. [Reference manifest](section3/reference_materials.json) · [Release contract](section3/release_contract.py) · [Training implementation](section4/neural.py)

```sh
SECTION2_ORIGINAL=section3/runs/benchmark_01/verification/audited_section2.md

python -m section3.run_benchmarks \
    --release-root "$RELEASE_ROOT" --release-archive "$RELEASE_ARCHIVE" \
    --receipt "$RELEASE_RECEIPT" --section2 "$SECTION2_ORIGINAL" \
    --output-dir section3/runs/rebuild

python -m section4.train --release-root "$RELEASE_ROOT" \
    --benchmark-run section3/runs/rebuild --run section4/runs/rebuild
python -m section4.freeze --release-root "$RELEASE_ROOT" \
    --benchmark-run section3/runs/rebuild --run section4/runs/rebuild
python -m section4.predict_test --release-root "$RELEASE_ROOT" --run section4/runs/rebuild
python -m section4.final_evaluation --release-root "$RELEASE_ROOT" \
    --benchmark-run section3/runs/rebuild --run section4/runs/rebuild
```

The follow-up source directories retain the evaluation code and aggregate outputs. Exact replays also need the run-specific claim snapshots and, for applicable stages, original advisory issue-time archives, radar crops and intake join tables. See the linked results for the evaluated cohorts and the acquisition code in each experiment for source locations. [Rainfall acquisition](section4_rainfall/rain/acquire.py) · [Weather text acquisition](section4_multimodal/text/acquire.py) · [Whole-storm weather acquisition](section4_storm_modalities/weather/acquire.py) · [Surge advisory acquisition](section4_storm_surge/archive/acquire.py)

## From claim estimates to flood maps

The claim experiments showed how much estimates could vary when the same tabular model moved to a new loss period. The next part of the project tests a different prediction task. Before-and-after radar images contain spatial patterns that convolution and U-Net skip connections can use to locate newly flooded pixels. The flood-mapping experiment benchmarks those models against simpler approaches on whole held-out floods. [Satellite flood mapping](../satellite/)
