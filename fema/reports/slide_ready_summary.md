# Slide-ready Section 1 summary

## 1. Problem and population
Predict observed positive building-payment severity in Florida, loss years 2000–2023, in constant 2025 dollars. Unit: published NFIP record/transaction. 234,473 raw; 153,051 retained. No frequency/premium/ultimate-loss claim.

## 2. Data preparation
Original FEMA v3 full cohort; official BLS CPI; verified count/checksums. Fixed split counts: train 98,832, validation 7,805, test 46,414. Train-only medians/scaling/vocabularies; 115 float32 neural columns. IDs and payout/post-loss fields excluded.

## 3. Five empirical findings
- Mean $52,314, median $19,818, IQR $52,661, P99 $426,076, and maximum $15,509,222 (2025 dollars).
- The largest 1% of claims account for 14.8% of paid dollars; The largest 5% of claims account for 36.2% of paid dollars; The largest 10% of claims account for 50.9% of paid dollars.
- The most represented county is Miami-Dade (17,453 claims). Manatee: n=863, median $15,447; Sarasota: n=631, median $11,501; Charlotte: n=621, median $12,835.
- September 2017 is the highest-volume training loss month (29,574 published records); the three largest months account for 46.5% of training-period published records.
- At lag 1, ACF changes from 0.414 in log1p count levels to -0.261 after first differencing; lag-12 values are 0.238 and -0.024, respectively.

## 4. Course-based temporal context
Peak month 2017-09-01: 29,574 source records. Top three months: 46.45% of training universe. Log1p-count lag1 ACF 0.414; first difference -0.261. Correct centered 2x12, classical period12 and robust STL are descriptive and excluded from X.

## 5. Limits and next step
Positive paid-to-date selection; development and retrospective timing; no property identifier; missing event groups; changing codes and coverage. Later compare OLS/Gaussian benchmark and Dense ReLU regression; Gamma/log-link optional. No models trained in Section 1. See report captions and course_alignment.csv for evidence.
