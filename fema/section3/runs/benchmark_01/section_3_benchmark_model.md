# 3. Benchmark model

**Ray Odian · Florida NFIP building-payment severity · Model development**

## 3.1 Purpose and baseline rationale

The prediction unit is one published Florida NFIP claim record with an observed, finite, positive building payment. The response is that building payment in constant 2025 US dollars. The estimand is the conditional mean of the payment given nine building and coverage predictors, within this restricted cohort. Positive-payment severity has a different denominator from premiums, flood occurrence or loss per insured property. Timing and claim development limit interpretation to the retrospective extract.

Ordinary least squares (OLS) supplies the named course benchmark. The training mean measures how much accuracy the fitted predictors add over one constant prediction. Ridge tests shrinkage in the same linear representation. A log-link Gamma GLM models a positive conditional mean. Histogram gradient boosting allows nonlinearities and interactions among the same inputs. *Deep Learning Final Project Guidelines.pdf*, §§3–4, calls for an evaluated conventional baseline and an eventual comparison with a deep learning model on separate training, validation and test data. The additional estimators and their grids are project choices.

Salas et al. found that XGBoost led the comparison across 11 high-claim counties. Only XGBoost entered their later-year window experiments. Their coastal R² of 0.807 describes distribution agreement after bias correction. Here, the tree challenger is a histogram-based estimator and the score concerns individual records. In French motor severity data, Holvoet et al.’s Table 12 gives ordinary boosting lower deviance than both GLM-based neural hybrids on five of six folds. These results motivate a nonlinear conventional challenger alongside OLS. [Salas et al., Eq. 19 and §§6.1–6.4](https://arxiv.org/html/2212.08660v1#S6.SS1) · [Holvoet et al., Tables 12–13](https://arxiv.org/pdf/2310.12671v4#page=44)

Delong et al. scored a conditional Gamma mixture by validation log likelihood on French motor claims. Their extreme-tail result came from a separate simulation. The single-mean Gamma GLM below addresses a different question and is assessed in dollars. *IDC_6200_Slides_1 (1).pdf*, pp. 2 and 8, distinguishes the response distribution, linear predictor and link function. A skewed marginal payment distribution alone cannot establish a conditional Gamma law. [Delong et al., §3.2, Fig. 3.7 and §4](https://lukaszdelong.pl/wp-content/uploads/2021/04/Gamma_MDN.pdf#page=30)

## 3.2 Inputs and evaluation design

The verified Section 1 release contains 153,051 eligible records. The 2000–2018 training set has 98,832 records and the 2019–2020 validation set has 7,805. The 46,414 records from 2021–2023 are reserved for the final comparison. Release verification replayed both saved preprocessors on every split, reproducing all six input matrices bit for bit. The release verifier recorded 161 passes and two design limitations. Its test-file access concerned integrity. This analysis scored training and validation records only. [Freeze manifest](benchmark_freeze.json)

The classical design has 108 ordered columns from building age, inflation-adjusted building coverage (log-transformed), occupancy group, rated flood zone, county, floor code, elevated-building indicator, basement/enclosure/crawlspace type and post-FIRM status. Reference categories, train-fitted scaling and imputation, missingness indicators, rare groups and unsupported-category handling come directly from Section 1. The common occupancy grouping covers 31,742 newer-code test records. Dates, IDs, event identifiers and payment-administration fields stay outside the predictor matrix. County enters through its existing encoded columns. Its audit field identifies subgroups later in this report.

The training design with an intercept has rank 109 of 109 and a condition number of 232.00. The classical estimators that require an intercept fit their own. *Week 3 optimization algorithms.pptx*, slides 2–3, motivates input normalization. Here the release fixes the training-based numeric scaling. Splits remain chronological throughout, following the separate development and test roles in *Week 2 part 2 regularization.pptx*, slides 2–5.

Every record has weight one. The common scored prediction is the greater of zero and the finite raw dollar prediction. For a positive payment, replacing a negative prediction by zero reduces both absolute and squared error. Predictions retain full precision and may exceed coverage. Model selection minimizes validation RMSE. RMSE emphasizes large errors and aligns with squared-error training for the conditional mean. MAE measures error on the original dollar scale with less weight on extreme discrepancies. R² uses the mean of the evaluated split in its denominator and can be negative. Signed bias is mean predicted minus observed dollars. The aggregate ratio divides the predicted total by the observed total on those same rows.

## 3.3 Training and selection

The pre-fit specification fixed 21 configurations, seed 42 and a CPU thread limit of 4. Parameter estimates such as the OLS coefficients use training records. Hyperparameters such as the Ridge penalty and tree count are selected using validation RMSE. The search used the prescribed chronological validation window without additional cross-validation. Full-precision validation RMSE followed by candidate ID determined the winner within each family and overall. Each retained estimator remains fitted to the original training rows. [Frozen specification](benchmark_config.json) · [Complete candidate and attempt ledger](results/candidate_results.json)

| Family | Training objective and fixed search |
|---|---|
| Training mean | One fit. Predict the training target mean, $52,314.44, for every record. The validation mean only enters the validation R² denominator. |
| OLS | One fit. Minimize summed squared dollar errors with a free intercept and unconstrained coefficients. Score OLS with nonnegative projection. |
| Ridge | Seven SVD fits. Minimize mean squared error plus λ times the sum of squared coefficients, leaving the intercept free. λ ranged from 0.000001 to 1 in powers of ten. The estimator uses α = 98,832 × λ because its objective sums the squared errors. This penalty acts in the frozen encoded units and depends on the reference coding. |
| Gamma GLM | Four fits with α of 0, 0.01, 0.1 and 1 applied directly. The log link gives a positive mean with log μ = intercept + Xβ. Fit the dollar target divided by its training mean and multiply the prediction by that mean before scoring. The scaling shifts the unpenalized intercept. The optimization uses Gamma deviance with a penalty where α is positive. |
| Histogram gradient boosting | Eight squared-error fits from the Cartesian product of learning rates 0.05 and 0.1, maximum leaves 15 and 31, and 100 and 300 iterations. The minimum leaf size is 100, L2 penalty zero, and every encoded feature is numeric. Internal early stopping is disabled to preserve the specified validation period. |

For Gamma, the predeclared tolerance is 10⁻⁸ and the initial iteration cap is 2,000. A convergence-only retry permits 5,000 iterations at the same penalty and tolerance. Failed or nonfinite fits remain in the ledger and are ineligible for selection. The run attempted all 21 configurations. 21 were eligible. The four Gamma fits used newton-cholesky. The ledger records 0 convergence retries and 918.27 seconds of summed candidate fitting time. The fit time in the family table applies to the retained candidate. Iterations for the converged Gamma fits were α=0 (6), α=0.01 (5), α=0.1 (5), α=1 (4).

Implementation follows scikit-learn 1.7.2. [OLS](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LinearRegression.html) · [Ridge](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.Ridge.html) · [GammaRegressor](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.GammaRegressor.html) · [Histogram gradient boosting](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)

## 3.4 Development results

Gamma GLM (B3-04) had the lowest validation RMSE, **$66,510.45**, with MAE **$42,947.68**. RMSE fell by $3,586.58 (5.12%) against the training mean and $9,361.21 (12.34%) against OLS. The selected model predicted 107.90% of observed validation dollars, with a signed mean error of $3,731.41 per record.

OLS lowered training RMSE from $126,861.45 for the mean to $117,087.22. On validation, the same two procedures scored $70,097.02 and $75,871.66, respectively. The tree ensemble scored $106,364.17 in training and $90,605.94 in validation. The constant predictor itself had different errors across periods, so comparing model ranks within each period is more informative here than treating the raw train–validation gap as a measure of overfitting.

| Family                          | Selected settings                | Train RMSE   | Val RMSE   | Val MAE    | Val R²   | Val bias   | Val ratio   | Fit (s)   |
|:--------------------------------|:---------------------------------|:-------------|:-----------|:-----------|:---------|:-----------|:------------|:----------|
| Training mean                   | Training mean                    | $126,861.45  | $70,097.02 | $44,892.04 | -0.005   | $5,093.05  | 1.108       | 0.002     |
| OLS with nonnegative projection | Intercept, unconstrained         | $117,087.22  | $75,871.66 | $53,688.33 | -0.178   | $20,801.07 | 1.441       | 7.023     |
| Ridge                           | λ=1, α=98832                     | $123,000.97  | $67,203.81 | $45,119.96 | 0.076    | $9,070.33  | 1.192       | 3.009     |
| Gamma GLM                       | α=1, log link                    | $122,979.96  | $66,510.45 | $42,947.68 | 0.095    | $3,731.41  | 1.079       | 2.104     |
| Histogram gradient boosting     | Rate 0.05, 31 leaves, 100 rounds | $106,364.17  | $90,605.94 | $50,188.65 | -0.680   | $14,803.41 | 1.313       | 22.538    |

*Table 1. Family winners on identical rows. Error and bias are 2025 dollars. R² and aggregate ratios are unitless. Timing is specific to this environment. Full precision, candidate IDs and unavailable-family reasons are retained in the [family comparison](results/family_comparison.csv).*

![Training and validation RMSE and MAE by conventional model family](figures/01_model_comparison.png)

*Figure 1. Training and validation scores by selected family. Differences between periods can reflect event mix and temporal shift as well as model fit.*

| Family                          | Gain vs mean   | Gain vs mean (%)   | Gain vs OLS   | Gain vs OLS (%)   | Predict train (s)   | Predict val (s)   |
|:--------------------------------|:---------------|:-------------------|:--------------|:------------------|:--------------------|:------------------|
| Training mean                   | $0.00          | 0.00%              | $5,774.64     | 7.61%             | 0.001               | 0.0003            |
| OLS with nonnegative projection | −$5,774.64     | -8.24%             | $0.00         | 0.00%             | 0.035               | 0.0126            |
| Ridge                           | $2,893.22      | 4.13%              | $8,667.86     | 11.42%            | 0.024               | 0.0019            |
| Gamma GLM                       | $3,586.58      | 5.12%              | $9,361.21     | 12.34%            | 0.017               | 0.0025            |
| Histogram gradient boosting     | −$20,508.91    | -29.26%            | −$14,734.28   | -19.42%           | 1.194               | 0.1517            |

*Table 2. Validation RMSE improvement equals reference RMSE minus candidate RMSE. The percentage uses reference RMSE as its denominator. A negative value indicates a higher error.*

| Family                          | Negative raw   | Fraction negative   | Raw minimum   | Raw RMSE   | Projected RMSE   | Raw MAE    | Projected MAE   |
|:--------------------------------|:---------------|:--------------------|:--------------|:-----------|:-----------------|:-----------|:----------------|
| Training mean                   | 0              | 0.00%               | $52,314.44    | $70,097.02 | $70,097.02       | $44,892.04 | $44,892.04      |
| OLS with nonnegative projection | 425            | 5.45%               | −$111,557.12  | $76,310.10 | $75,871.66       | $54,626.78 | $53,688.33      |
| Ridge                           | 12             | 0.15%               | −$14,712.99   | $67,205.31 | $67,203.81       | $45,129.59 | $45,119.96      |
| Gamma GLM                       | 0              | 0.00%               | $16,264.16    | $66,510.45 | $66,510.45       | $42,947.68 | $42,947.68      |
| Histogram gradient boosting     | 2              | 0.03%               | −$12,469.49   | $90,606.25 | $90,605.94       | $50,190.33 | $50,188.65      |

*Table 3. Impact of the common zero floor on validation predictions. Counts and minima refer to raw predictions. Selection uses the projected scores. Training and validation diagnostics for every candidate are in the [candidate results](results/candidate_results.csv).*

## 3.5 Validation error analysis

*The local benchmark run generates the paired validation scatterplot.*

*Figure 2. Observed and predicted payments on the same 7,805 validation records for OLS and the selected conventional procedure, where available.*

For Gamma GLM, 2,574 of 7,805 validation payments (32.98%) exceeded the prediction. Points above the identity line indicate underprediction. The stored comparisons use all payments in 2025 dollars. Comparing the same IDs, the selected model had a smaller absolute error than OLS on 4,548 records (58.27%).

*The local benchmark run generates the paired validation scatterplot.*

*Figure 3. Residuals use observed minus projected payment. The horizontal zero line indicates exact agreement.*

Residuals are observed minus predicted dollars. Positive residuals lie above the zero line. Signed bias in the tables reverses that sign. For the 38 validation payments at or above the training P99, the average residual was $537,678.94. This group is defined using the realized amount, so its residuals describe the missed dollars after the event.

![Observed and predicted validation means in training-defined prediction bins](figures/04_calibration.png)

*Figure 4. Validation calibration by projected-payment bins fixed from each retained model’s training predictions.*

Training prediction quantiles defined approximately ten bins per model. Duplicate edges were merged and the outer edges cover the prediction range. The constant baseline has one bin. The selected model has 10 populated validation bins. In its highest populated prediction bin (819 records), the mean predicted payment was $81,758.56 and the mean observed payment was $116,892.47. A gap between these means measures error for claims grouped by a prediction available before seeing their payments. Bin means are descriptive, particularly for sparse bins. [Bin means, edges and counts](results/calibration_bins.csv)

![Validation squared-error contributions from mutually exclusive severity bands](figures/05_tail_error.png)

*Figure 5. Each bar partitions the family winner’s total validation squared error by training-defined observed-payment bands.*

The training payment thresholds were $125,174.16 (P90) and $426,075.97 (P99). The two cumulative rows overlap. The stacked figure instead partitions total validation squared error into three disjoint bands. The upper band contained 0.49% of validation records and accounted for 34.67% of the selected model’s squared error.

OLS improved on the training mean in the P99 tail ($514,117.64 versus $618,347.75 RMSE). Across the 7,178 records below training P90, however, OLS had signed bias of $32,042.19 and RMSE of $62,125.60, compared with $38,039.58 RMSE for the training mean. Boosting also had lower P99-tail RMSE than Gamma GLM ($485,811.18 versus $561,260.90), but had much larger errors across the more numerous below-P90 payments ($79,345.80 versus $38,264.37 RMSE). Those records explain why better prediction of the largest payments coexisted with worse overall validation RMSE.

| Validation payment       | Threshold   | Records   | RMSE        | MAE         | Signed bias   | Share of total SSE   |
|:-------------------------|:------------|:----------|:------------|:------------|:--------------|:---------------------|
| At or above training P90 | $125,174.16 | 627       | $195,714.67 | $153,751.02 | −$151,655.64  | 69.56%               |
| At or above training P99 | $426,075.97 | 38        | $561,260.90 | $537,678.94 | −$537,678.94  | 34.67%               |

*Table 4. Cumulative upper-tail validation diagnostics for the selected model. SSE denotes total squared error. These groups require observed outcomes and are available only retrospectively. [All families, cumulative and disjoint bands](results/tail_diagnostics.csv)*

| Group     | Level          | Records   | RMSE        | MAE        | Signed bias   | Aggregate ratio   | Sparse (<30)   |
|:----------|:---------------|:----------|:------------|:-----------|:--------------|:------------------|:---------------|
| Loss year | 2019           | 582       | $88,230.44  | $48,307.10 | $7,552.59     | 1.143             | No             |
| Loss year | 2020           | 7,223     | $64,442.43  | $42,515.84 | $3,423.52     | 1.073             | No             |
| Occupancy | nonresidential | 559       | $126,620.68 | $74,955.38 | −$39,016.93   | 0.599             | No             |
| Occupancy | residential    | 7,246     | $59,397.30  | $40,478.42 | $7,029.28     | 1.162             | No             |

*Table 5. Selected model’s validation errors by loss year and by corrected occupancy. Each grouping covers the full validation set. Sparse groups have fewer than 30 records.*

For the selected model, aggregate predicted payments were 114.29% of observed payments in 2019 and 107.32% in 2020. The county breakdown contains 49 recorded levels. 33 have fewer than 30 records and together cover 251 observations. The tables preserve missing metadata as a separate level when present. The full county table includes counts, sparse flags and reasons for undefined metrics. The aggregate result also masks differences by occupancy. It predicted 116.21% of observed residential dollars and 59.87% of observed nonresidential dollars. County- and year-specific differences describe realized errors during these two years. They do not identify an effect of location or event exposure. [Full subgroup results](results/validation_subgroups.csv)

## 3.6 Limitations and the final comparison

Validation selected the lowest RMSE among 21 configurations. Selection can make this estimate optimistic. Changes in storm mix or administrative practice can alter the relationship between covariates and payments across loss periods. Two validation years provide little information about temporal uncertainty. The published claim ID does not identify individual properties across losses, and catastrophe exposures can correlate record errors. The retrospective extract does not establish when each predictor value became available. Uncertainty intervals based on independent claim records and causal coefficient interpretations would require assumptions this design cannot substantiate.

Section 4 will compare its frozen neural procedure against both OLS and Gamma GLM (B3-04). A difference in performance can reflect model form, regularization, optimization and representation. The nine underlying predictors are shared. The course notebook *Training_a_Deep_Neural_Network_with_Time_Series_Data_final.ipynb*, cells 19–22, illustrates a dense scalar-output regression model trained with squared error. Here each example is one claim record with 115 neural columns.

Two extensions have empirical motivation. FT-Transformer led many neural comparisons in a tabular benchmark, with tuned trees ahead on California Housing, Adult and Yahoo. In the later TabM benchmark, TabM-mini with piecewise-linear numerical embeddings had the strongest mean rank in the main comparison. Their benchmarks leave the Florida comparison open. [Gorishniy et al. (2021), Tables 1, 2 and 4](https://proceedings.neurips.cc/paper_files/paper/2021/file/9d86d83f925f2149e9edb0ac3b49229c-Paper.pdf#page=6) · [Gorishniy et al. (2025), Table 1 and Figs. 3–4](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=7)

**Test status.** Not evaluated — reserved for the final comparison. The course’s benchmark–neural comparison remains pending until the neural model and its selection procedure are frozen. [Section 4 handoff](section_4_handoff.md)

The source archive has SHA-256 `6c77c73be7fdbf45a03d6ea038aba641bb1a20399682ef3f61c2d6f234237dc1`. The audited literature review `FEMA_NFIP_Section_2_Literature_Review.md` has SHA-256 `5b40e1155cfa9729d062edb775422557c900c331ed6d96a18fab9f7ceeb47d33`. The pre-fit configuration has SHA-256 `5d23dbc6115d7e7ddff186cd4c8a93d44c21cc501f11e142d3edd4165450d5b3`. [Freeze and ordered schema](benchmark_freeze.json)
