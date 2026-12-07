# Section 4 handoff

**The named baseline is OLS with nonnegative projection. The validation-selected conventional model is Gamma GLM (B3-04).** The development run froze training-only models. The test comparison remains pending.

| Family                          | Candidate   | Validation RMSE (2025 USD)   | Validation MAE (2025 USD)   | Saved wrapper      |
|:--------------------------------|:------------|:-----------------------------|:----------------------------|:-------------------|
| OLS with nonnegative projection | B1-ols      | 75871.66154101453            | 53688.32568010958           | `models/B1.joblib` |
| Gamma GLM                       | B3-04       | 66510.44777578022            | 42947.68360780574           | `models/B3.joblib` |

The values above are full-precision validation results for comparison during development. The selection criterion is projected dollar RMSE on the fixed validation IDs. Scores and training/prediction times for all eligible family winners are in [family_comparison.csv](results/family_comparison.csv). The [freeze manifest](benchmark_freeze.json) records candidate IDs, ordered features and model/configuration hashes. The local development prediction files retain observed, raw and projected dollar values and record IDs for the two development splits.

## Build and select the neural procedure

1. Use the verified release with SHA-256 `6c77c73be7fdbf45a03d6ea038aba641bb1a20399682ef3f61c2d6f234237dc1` and its existing preprocessing. Align by the released order and IDs. Positive observed building payments in 2025 dollars are the target. Train on the 98,832 records from 2000–2018 and select with the 7,805 records from 2019–2020. Use the same nine predictors, including the corrected common occupancy grouping. Section 4 uses the 115-column neural matrix. The conventional models use the corresponding 108-column classical matrix and their saved intercept conventions.
2. Fit weights using training records only. Reserve validation for architecture, regularization, optimizer, stopping and other selection decisions. Freeze the architecture, hyperparameters, seed policy, stopping procedure, selected weights and selection decision before accessing test outcomes. Keep the training-only model for final scoring. Select seeds and any ensemble rule during development.
3. Use finite raw dollar predictions. Apply the shared floor at zero before calculating all primary metrics. Compare on equal record weights with dollar RMSE, MAE, split-relative R², signed bias (predicted minus observed), and the ratio of predicted to observed totals. Fix the tail cutoffs at training P90 $125,174.16 and P99 $426,075.97. Retain negative raw counts/fractions and minima for interpretation. Residuals are observed minus projected prediction.
4. Freeze both sides before one final comparison on the same 46,414 records from 2021–2023. Require exactly the original test IDs in order. Evaluate OLS, the selected conventional procedure and the frozen MLP together. Compare validation and test performance, absolute and percentage RMSE gains, signed dollar errors, tail behavior, aggregate bias, fitting/prediction cost and model complexity. Describe whether any predictive gain justifies additional complexity. Treat the final test comparison as terminal for these procedures.

## Run the final comparison after freezing

The future evaluator takes a neural freeze JSON, a prediction Parquet and the measured neural inference time. The JSON identifies weights by a relative `model_path` and `model_sha256`, and records `release_sha256`, `benchmark_freeze_sha256`, `architecture`, `hyperparameters`, `seed_policy`, `stopping_procedure`, `selection_decision`, `training_seconds`, `parameter_count` and `frozen_utc`. Record `fit_partition` as `train`, `selection_partition` as `validation`, `test_evaluated` as false and `neural_columns` as 115. Compute `benchmark_freeze_sha256` from the exact [benchmark_freeze.json](benchmark_freeze.json) bytes.

After freezing, run the fixed neural model on the test features, time that inference, and write one row per released ID with columns `id` and `raw_prediction` in 2025 dollars before projection. Freeze the neural weights before generating these predictions. The scorer binds the supplied prediction file to its recorded hash. Include a `validation_metrics` object with `rmse` and `mae` in the neural freeze for the side-by-side development comparison. Replace the three future paths below with the frozen artifacts and new comparison directory. Supply the observed inference seconds in the shell variable. The conventional run and verified extraction paths are resolved for this run.

```sh
python3 section3/final_comparison.py \
  --run "$BENCHMARK_RUN" \
  --release-root "$RELEASE_ROOT" \
  --neural-freeze /path/to/frozen/neural_freeze.json \
  --neural-predictions /path/to/frozen/neural_test_predictions.parquet \
  --neural-predict-seconds "$MEASURED_NEURAL_PREDICT_SECONDS" \
  --output-dir /path/to/new/final_comparison
```

The evaluator writes `final_scores.csv`, `final_tails.csv` and `comparison_receipt.json` for the paired test comparison. Section 3 produced no test performance estimates. An executed joint evaluation is required to satisfy the course’s final comparison requirement.
