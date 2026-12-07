# Integrity-review corrections: independent closeout audit

The independent export review identified a substantive representation problem that the previous audit did not catch. The earlier checks established finite values, shapes, ID/target alignment and training-only numerical preprocessing; they did **not** establish semantic comparability of occupancy labels across coding eras. The previous claim that no implementation gaps remained was therefore too strong. This revision corrects the source pipeline and regenerates both representations; it is not a report-only clarification or an edit to array bytes.

**Final status:** all requested corrections implemented and verified. 62 software tests pass; 20 code cells executed in a fresh kernel. The separate clean-output rebuild reproduces arrays, key tables and report. Final direct-script delivery audit: **PASS**. Checked UTC: 2026-11-19T18:17:41.150744+00:00.

## 1. Confirmed original defect and corrected representation

The preserved before-correction arrays independently confirm the external review. Raw codes 11–19 occur in 31,742/46,414 test records (68.39%) and no training/validation records. In the original 140-column neural matrix, zero-based column 12 is zero in every training/validation row but activates for all 31,742 new-code test rows. In the original classical matrix, those records have all-zero occupancy blocks, with legacy code 1 as the reference; 43,849 total test rows share that block. Thus structural checks alone could pass while the information supplied to later models was semantically unsuitable.

The corrected primary predictor is a **project-defined common residential/nonresidential category**, based on the official FEMA descriptions. It is not an official one-to-one crosswalk and does not subtract ten from codes:

| Common meaning | Preserved raw codes |
|---|---|
| Residential | 1, 2, 3, 11, 12, 13, 14, 15, 16 |
| Nonresidential | 4, 6, 17, 18, 19 |

Missing and undocumented raw values remain distinguishable. The original `occupancyType` remains in the auditable data; `occupancy_group` enters X. Coarsening sacrifices single-family/multiunit/mobile/condominium detail in return for a common meaning with training support. It does not demonstrate that era-specific effects or model performance have been learned.

| Partition | Residential | Nonresidential |
|---|---:|---:|
| Training | 92,065 | 6,767 |
| Validation | 7,246 | 559 |
| Test | 43,982 | 2,432 |

Independent probes cover every official code. In particular, code 14 maps to residential and differs from legacy code 4; code 18 maps to the trained nonresidential state. Direct checks on the regenerated **actual** test arrays show 2,432 nonresidential rows activate the classical nonresidential column, including all 1,792 new-code nonresidential records. The residential rows use the deliberately defined, training-supported common reference, rather than an accidental legacy-code-1 fallback.

## 2. Deterministic policy for every categorical field

Conceptual vocabularies, rare pools and support decisions are fitted on training only. The conceptual design contains 137 columns. The pipeline removes all 22 columns that are identically zero in training, including unused categorical states and a never-observed numeric missingness indicator. Every one of the 115 exported neural columns was independently confirmed to activate in training.

A genuinely unsupported categorical state receives an all-zero **predictive block** for that field. Separate diagnostics preserve missing, undocumented and valid-unseen states, source-state availability, pooled state, training support and whether a whole feature was excluded. This avoids activating an input coefficient with no empirical training observations; it is not a learned unseen-state effect or a guarantee of calibrated out-of-distribution predictions. The classical representation is a reference-coded subset of the retained neural columns.

Both preprocessing objects, conceptual/projected schemas, feature order, column lineage and diagnostics were regenerated from reusable source. The final matrices have **115 neural columns and 108 classical columns**, from the same nine retained source/derived predictors. Twenty-five fewer neural columns than the original 140 reflect three fewer occupancy-detail columns plus twenty-two never-active input columns, not twenty-five newly learned categories.

Evidence: `artifacts/preprocessing_manifest.json`, `tables/training_column_support.csv`, `tables/output_schema.csv`, `tables/classical_output_schema.csv`, `tables/feature_register.csv`, `data/processed/categorical_state_diagnostics.parquet`, `tests/test_category_semantics.py`, `tests/test_semantic_verify.py`, and `tables/verification.json`.

## 3. Missing gross payments: administrative pattern, not imputed zeros

The training source universe contains 161,722 records before positive-payment selection. Gross building payment is missing in 58,059 (35.90%); 53,452 of these (92.06%) carry a nonpayment-reason code, compared with 2,887/103,663 (2.78%) observed-finite-payment records.

All 58,059 missing-gross records have recorded net building payment zero, missing contents and ICC payment amounts, and no most-recent-payment date. Yet 56,556 have positive recorded building coverage. The top missing-payment reason groups are code 06 (18,360, not actual flood), 97 (8,352, other), 20 (6,940, no demonstrable damage), 01 (6,463, denied/loss below deductible) and 99 (4,931, erroneous assignment), using the actual cached official definitions.

The source population is administratively differentiated and should not be treated as a random sample of unobserved positive losses. However, 101 positive-payment training records also carry a reason code. Administrative metadata are therefore not a perfect target surrogate. Missing, observed zero, negative and positive payments remain distinct; no missing target is converted to zero or imputed. Administrative fields remain outside X. These descriptive comparisons do not identify a formal missing-data mechanism or a causal effect.

Evidence: `tables/payment_availability_training.csv`, `tables/nonpayment_reason_training.csv`, `tables/payment_missingness_by_year.csv`, `tables/payment_missingness_by_occupancy.csv`, `tables/payment_missingness_by_county.csv`, the revised Figure 1 and the report's target-selection discussion.

## 4. The oldest age category is actually plotted

The eight 120–200-year training buildings were already retained. The old display's minimum-group filter hid that category even though its summary table contained the records. The corrected plot shows the `120–200` row with **n=8**, and explicitly uses a count-only display for the sparse group rather than an unsupported detailed severity interval. The 402 missing-age records remain visible. The plotted age categories now sum to **98,832**, matching every retained training record. Maximum observed age remains 136.94 years; no extra cohort exclusion was introduced.

Evidence: `tables/age_plot_display.csv`, `tables/relationship_age_bins.csv`, revised Figure 7 and `tests/test_integrity_eda.py`.

## 5. Preservation, execution and scope

- Original raw claims SHA-256 is unchanged. The existing first-page provenance limitation remains disclosed; no historical response was rewritten.
- Original retained row IDs, chronological partitions and constant-dollar targets are unchanged. All six ID/target array files match their before-correction byte hashes; shared cohort columns and split assignments also reconcile in the delivery audit.
- Before-correction data, reports, schema and preprocessing artifacts remain under `data/correction_history/pre_integrity_review/`; the original review and its safely extracted evidence are recorded under `provenance/integrity_review_evidence/`.
- Both new representations are finite float32 arrays with exact saved ID/target ordering. The report, notebook, configuration, schemas, reusable modules, serialized preprocessing objects, tests and course alignment describe the corrected design together.
- No prediction model was fitted. Held-out features were inspected for schema/semantic compatibility. Held-out targets were used only for eligibility/formula/alignment/preservation checks; no validation/test outcome distributions, associations or performance were analyzed.

The dataset remains conditional on positive observed insured building payment, with paid-to-date development, retrospective feature timing and absent genuine property identifiers. Common category meanings and deterministic fallback remove avoidable representation failures, not all temporal population or conditional-response shifts.

## Correction checklist

| Review requirement | Final disposition | Evidence |
|---|---|---|
| Preserve raw snapshots, eligibility, IDs, splits and targets | PASS | Baseline hashes; delivery invariance checks |
| Common documented occupancy meaning; retain raw codes | PASS | Config, mapping table, independently checked actual matrices |
| Deterministic unseen policy for every categorical field | PASS | Training activation mask, fixed projection and separate diagnostics |
| Regenerate both representations, preprocessing objects and schemas | PASS | 115/108 columns; exact projections, metadata and serialized artifacts |
| Explain training administrative payment availability | PASS | Full-source training tables; no target recoding or administrative leakage |
| Display 120–200-year group and reconcile plotted counts | PASS | n=8 count-only row; all 98,832 including 402 missing ages |
| Fresh execution, clean reproduction and matched report | PASS | Execution, reproduction, test and delivery records |

## Reproduction and evidence records

Use the commands in `README.md`. The current successful records are `reports/test_results.json`, `reports/notebook_execution.json`, `reports/cached_reproduction.json`, `reports/delivery_audit.json` and final visual QA. The archived source review is ``FEMA_NFIP_Data_Integrity_Review.html`` (SHA-256 `1f5b0daf89e51bf224db1c7e4bc8d4552a1892d7c54dff29ac7a8bbb74582e6d`). The embedded review scripts were inspected/extracted as evidence and were not executed as instructions; empirical corrections were implemented in the project's source pipeline.
