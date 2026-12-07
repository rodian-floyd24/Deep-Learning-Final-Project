# Section 4. Deep learning for Florida NFIP claim severity

## 4(a). Architecture and rationale

The prediction target is the expected positive, observed building payment for one Florida NFIP claim record, in constant 2025 US dollars. The network estimates a conditional mean using building age, inflation-adjusted coverage, corrected occupancy group, rated flood zone, county, FEMA floor/building-type category, elevation indicator, basement or enclosure type, and post-FIRM construction status as its nine predictors. The extract measures payments recorded at extraction. Ultimate settlement may differ. Restriction to positive payments defines a severity analysis. Missing building payments and observed zeros have distinct administrative meanings and both fall outside this estimand.

A multilayer perceptron (MLP) maps 115 encoded inputs through two fully connected ReLU layers, applies dropout after each hidden activation, and returns one linear output. The narrow candidate uses 10 units in each layer, following cells 19–22 of the course notebook *Training_a_Deep_Neural_Network_with_Time_Series_Data_final.ipynb*. The 64- and 32-unit alternative allows the association between coverage and average payment to vary with other characteristics such as occupancy. Validation tests whether the added flexibility improves prediction. Each input describes one claim. The experiment adapts the course architecture to one vector per claim and uses Adam in place of the notebook’s SGD with momentum.

Projected OLS supplies the course baseline. The log-link Gamma GLM with regularization α = 1 was Section 3’s best conventional procedure by validation RMSE among 21 configurations. Gamma supplies the principal test of incremental accuracy over an actuarial severity model. The audited Section 2 review provides the severity-modeling context. [Section 2 review](../../../section3/runs/benchmark_01/verification/audited_section2.md) · [Section 3 handoff](../../../section3/runs/benchmark_01/section_4_handoff.md)

## 4(b). Temporal split and shared predictors

| Role | Loss years | Claim records | Neural columns | Classical columns |
|---|---|---:|---:|---:|
| Fit weights and preprocessing | 2000–2018 | 98,832 | 115 | 108 |
| Select and stop | 2019–2020 | 7,805 | 115 | 108 |
| Final paired evaluation | 2021–2023 | 46,414 | 115 | 108 |

The chronological split asks how a procedure built on earlier losses performs on later ones. The nine source variables are shared across models. The released inputs retain the training-fitted scaling, category vocabulary and column order. The project maps FEMA’s documented occupancy definitions into common residential and nonresidential groups across coding eras. Among retained claims, codes 11–19 occurred on 0 training, 0 validation and 31,742 test records (68.39% of test claims). This coding shift makes the common grouping important for interpreting the later period. [Occupancy crosswalk](../../../tables/occupancy_code_crosswalk.csv) · [Released split counts](../../../tables/occupancy_codes_by_split.csv)

Unseen categorical states follow the frozen all-zero block rule, while separate diagnostics retain their status. The classical design uses reference coding. Claim ID aligns records, and loss year supports diagnostics. Neither is an input to the estimators. [Schema and original benchmark freeze](../../../section3/runs/benchmark_01/benchmark_freeze.json)

Development used the first two periods. Before fitting the network, the original Section 3 wrappers reproduced validation RMSE and MAE of $75,871.66 and $53,688.33 for OLS and $66,510.45 and $42,947.68 for Gamma. Gamma’s projected predictions exceeded actual validation dollars by 7.90%, yet it underpredicted 38 of 38 claims above or at the training P99. These extremes contributed 34.67% of Gamma’s validation squared error. [Release and validation replay](preflight.json)

## 4(c). Training, validation and checkpoint selection

Let *s* be the mean positive payment in the training period. Here *s* = 52314.436567633362 dollars. Adam minimized the ordinary, unweighted mean of (yᵢ/s − f(xᵢ))². Multiplying this loss by s² gives unprojected dollar MSE at the same predictions. Each linear network output was converted to a raw dollar prediction s f(xᵢ). Evaluation used max(0, s f(xᵢ)), matching the conventional scoring rule. Projection changes the evaluation loss whenever a raw prediction is negative. Both raw and scored values were retained. Validation had 0 negative raw neural predictions (0.00%). Test had 0 negative raw neural predictions (0.00%).

The prespecified grid crossed widths, dropout and two fixed Adam rates. Weight decay was zero. Each fit initialized new weights and optimizer state and shuffled the training order each epoch. All 98,832 claims contributed once, including the final 16-record minibatch after 386 full batches of 256. Validation retained its released order. Python, NumPy, the PyTorch initializer and dropout generator, and a separate training-shuffle generator used the fit seed. The run used PyTorch 2.2.2 on a CPU with 1 intra-op and 1 inter-op thread. Inputs and weights were float32. Dollar metrics accumulated in float64. Week 2 part 2 (regularization, slides 2–5, 10–13 and 15) motivates a separate validation period, dropout and early stopping. Week 3 optimization (slides 2–3) and part 2 (slides 2–3, 12–13) motivate fixed input scaling, minibatches and Adam. [Pre-fit settings and seed policy](neural_config.json)

Each epoch ended with full inference-mode passes on training and validation, with dropout disabled. A strict decrease in unrounded projected validation RMSE saved the checkpoint. Exact epoch ties kept the earlier epoch. Training stopped after 12 epochs without improvement or at epoch 150. Across eligible seed-42 checkpoints the decision rule minimized unrounded validation RMSE, then parameter count, then configuration ID. All eight grid fits and both additional seed fits yielded eligible checkpoints.

| ID   | Hidden widths   | Dropout   | Adam rate   | Parameters   | Best epoch   | Epochs run   | Validation RMSE   | Status   |
|:-----|:----------------|:----------|:------------|:-------------|:-------------|:-------------|:------------------|:---------|
| M01  | 10 × 10         | 0.0       | 0.0003      | 1,281        | 1            | 13           | $67,430.93        | eligible |
| M02  | 10 × 10         | 0.0       | 0.001       | 1,281        | 1            | 13           | $72,728.45        | eligible |
| M03  | 10 × 10         | 0.15      | 0.0003      | 1,281        | 1            | 13           | $67,365.61        | eligible |
| M04  | 10 × 10         | 0.15      | 0.001       | 1,281        | 1            | 13           | $72,033.12        | eligible |
| M05  | 64 × 32         | 0.0       | 0.0003      | 9,537        | 1            | 13           | $72,115.73        | eligible |
| M06  | 64 × 32         | 0.0       | 0.001       | 9,537        | 1            | 13           | $79,136.17        | eligible |
| M07  | 64 × 32         | 0.15      | 0.0003      | 9,537        | 1            | 13           | $70,951.51        | eligible |
| M08  | 64 × 32         | 0.15      | 0.001       | 9,537        | 1            | 13           | $78,479.28        | eligible |

The selected configuration was **M03**, with hidden widths 10 and 10, dropout 0.15, learning rate 0.0003, and 1,281 trainable parameters. Its best checkpoint came at epoch 1 of 13 completed. At that epoch projected training RMSE was $122,791.81 and projected validation RMSE was $67,365.61. The epoch’s averaged minibatch training loss was 6.24375 in squared normalized units. Across eligible grid fits, 8 of 8 recorded their lowest validation RMSE at the first evaluated epoch. At the end of the selected fit, training RMSE was $113,684.86 and validation RMSE was $77,921.94. Continued optimization reduced in-period error while increasing error in the subsequent loss years. Figure 1 compares train and validation with the same inference-mode scoring rule. [Epoch metrics](learning_history.csv) · [All fit outcomes](fit_results.json)

![Learning curves and checkpoint selection](figures/01_learning.png)

*Figure 1. Each gray line is one alternative seed-42 configuration. The selected network is highlighted. The dashed vertical line marks its lowest unrounded validation RMSE.*

| Seed   | Best epoch   | Epochs run   | Validation RMSE   | Fit seconds   | Status   |
|:-------|:-------------|:-------------|:------------------|:--------------|:---------|
| 42     | 1            | 13           | $67,365.61        | 18.47         | eligible |
| 43     | 1            | 13           | $67,819.25        | 22.49         | eligible |
| 44     | 2            | 14           | $67,797.62        | 28            | eligible |

Eligible seed runs spanned $67,365.61 to $67,819.25, a range of $453.63. The seed-42 margin over runner-up M01 was $65.32, smaller than the $453.63 range from changing the selected configuration’s seed. These three runs provide no sampling interval for the architecture difference. Three runs describe sensitivity to initialization and training order on these validation claims. Only the prespecified seed-42 checkpoint entered final scoring, with weights from the original training period. A fresh process reloaded it and verified raw and projected validation predictions across 7,805 claims. The maximum absolute raw difference was 0 dollars, against absolute tolerance 1e-05 dollars plus relative tolerance 1e-07. Before test scoring, the freeze bound the checkpoint to the schema, scale, projection, ordered identities, diagnostics, benchmark models and scoring implementation. [Seed sensitivity](seed_sensitivity.csv) · [Checkpoint replay](validation_replay.json) · [Neural freeze](neural_freeze.json)

## 4(d). Benchmark comparison and justification of complexity

All three frozen procedures scored the same 46,414 test records in one joint comparison. The paired rows preserve observed payment and raw and projected predictions under each unique ID. Table calculations below use the saved comparison. Each row receives equal weight. Mean signed error is prediction minus observation. Predicted/observed is the ratio of dollar totals. R² uses variation around the observed mean of the relevant period. [Joint evaluation receipt](final/comparison_receipt.json) · [Alignment and file identities](final/paired_receipt.json)

### Validation results · 2019–2020

| Model   | RMSE       | MAE        | R²     | Mean signed error   | Pred./obs.   | Predicted ($M)   | Observed ($M)   |
|:--------|:-----------|:-----------|:-------|:--------------------|:-------------|:-----------------|:----------------|
| OLS     | $75,871.66 | $53,688.33 | -0.178 | $20,801.07          | 1.441        | 530.92           | 368.56          |
| Gamma   | $66,510.45 | $42,947.68 | 0.095  | $3,731.41           | 1.079        | 397.69           | 368.56          |
| MLP     | $67,365.61 | $43,693.19 | 0.072  | $5,122.97           | 1.108        | 408.55           | 368.56          |

Validation served model selection. These scores motivated the frozen choice and can be optimistic for that procedure. [Validation comparison, full precision](results/validation_comparison.csv)

### Test results · 2021–2023

| Model   | RMSE        | MAE        | R²     | Mean signed error   | Pred./obs.   | Predicted ($M)   | Observed ($M)   |
|:--------|:------------|:-----------|:-------|:--------------------|:-------------|:-----------------|:----------------|
| OLS     | $256,381.28 | $92,576.59 | 0.019  | −$76,066.90         | 0.358        | 1,965.91         | 5,496.48        |
| Gamma   | $260,815.07 | $92,313.12 | -0.016 | −$69,781.94         | 0.411        | 2,257.62         | 5,496.48        |
| MLP     | $262,718.68 | $92,415.05 | -0.031 | −$69,128.95         | 0.416        | 2,287.93         | 5,496.48        |

The MLP’s signed improvement in test RMSE was **−$1,903.60 (-0.73%) relative to Gamma** and **−$6,337.40 (-2.47%) relative to OLS**. Each difference subtracts MLP RMSE from that comparator’s RMSE. The percentage uses that comparator’s own test RMSE as denominator. A negative result means the MLP had higher error. All three models underpredicted the total of $5,496,482,425.81. They predicted between 35.77% and 41.63% of observed dollars. MLP had the smallest aggregate shortfall, $3,208,551,251.20. [Test comparison, full precision](results/test_comparison.csv) · Paired test predictions (local artifact)

![Projected dollar errors by model and period](figures/02_errors.png)

*Figure 2. RMSE gives relatively greater weight to large misses. MAE gives each dollar of absolute error the same weight. The two panels use a common vertical scale.*

### Aggregate and large-claim errors

The P90 and P99 thresholds were $125,174.16 and $426,075.97, respectively, from the training payment distribution. The analysis uses full-precision thresholds in both periods. The first band ends immediately below P90. The second includes P90 and excludes P99. The final band includes P99 and above. These retrospective bands rely on realized severity and cannot identify extreme claims when scoring a new record. SSE share is each band’s sum of squared residuals divided by the same model’s period SSE. Dollar totals are in millions of constant 2025 dollars and rounded only for display. [Training thresholds](../../../section3/runs/benchmark_01/results/tail_thresholds.json)

**Validation bands**

| Model   | Observed band    | Records   | Observed ($M)   | Predicted ($M)   | Signed total ($M)   | Mean signed error   | SSE share   | P99 underpredicted   |
|:--------|:-----------------|:----------|:----------------|:-----------------|:--------------------|:--------------------|:------------|:---------------------|
| OLS     | Below P90        | 7,178     | 232.67          | 462.67           | 230.00              | $32,042.19          | 61.66%      | —                    |
| OLS     | P90 to below P99 | 589       | 111.37          | 62.29            | -49.08              | −$83,325.32         | 15.98%      | —                    |
| OLS     | P99 and above    | 38        | 24.52           | 5.95             | -18.57              | −$488,628.71        | 22.36%      | 38 (100.0%)          |
| Gamma   | Below P90        | 7,178     | 232.67          | 356.88           | 124.21              | $17,304.51          | 30.44%      | —                    |
| Gamma   | P90 to below P99 | 589       | 111.37          | 36.71            | -74.66              | −$126,750.91        | 34.89%      | —                    |
| Gamma   | P99 and above    | 38        | 24.52           | 4.09             | -20.43              | −$537,678.94        | 34.67%      | 38 (100.0%)          |
| MLP     | Below P90        | 7,178     | 232.67          | 368.01           | 135.34              | $18,854.63          | 30.47%      | —                    |
| MLP     | P90 to below P99 | 589       | 111.37          | 37.38            | -73.99              | −$125,626.33        | 32.66%      | —                    |
| MLP     | P99 and above    | 38        | 24.52           | 3.16             | -21.36              | −$562,102.43        | 36.87%      | 38 (100.0%)          |

**Test bands**

| Model   | Observed band    | Records   | Observed ($M)   | Predicted ($M)   | Signed total ($M)   | Mean signed error   | SSE share   | P99 underpredicted   |
|:--------|:-----------------|:----------|:----------------|:-----------------|:--------------------|:--------------------|:------------|:---------------------|
| OLS     | Below P90        | 33,295    | 1,598.26        | 1,187.73         | -410.53             | −$12,330.06         | 2.17%       | —                    |
| OLS     | P90 to below P99 | 11,597    | 2,356.36        | 583.97           | -1,772.39           | −$152,832.18        | 10.30%      | —                    |
| OLS     | P99 and above    | 1,522     | 1,541.85        | 194.21           | -1,347.65           | −$885,443.53        | 87.53%      | 1,522 (100.0%)       |
| Gamma   | Below P90        | 33,295    | 1,598.26        | 1,532.90         | -65.37              | −$1,963.24          | 1.58%       | —                    |
| Gamma   | P90 to below P99 | 11,597    | 2,356.36        | 588.89           | -1,767.47           | −$152,407.89        | 9.82%       | —                    |
| Gamma   | P99 and above    | 1,522     | 1,541.85        | 135.84           | -1,406.02           | −$923,796.54        | 88.60%      | 1,522 (100.0%)       |
| MLP     | Below P90        | 33,295    | 1,598.26        | 1,550.95         | -47.32              | −$1,421.20          | 1.56%       | —                    |
| MLP     | P90 to below P99 | 11,597    | 2,356.36        | 615.33           | -1,741.03           | −$150,127.58        | 9.39%       | —                    |
| MLP     | P99 and above    | 1,522     | 1,541.85        | 121.65           | -1,420.20           | −$933,116.27        | 89.05%      | 1,522 (100.0%)       |

For the frozen MLP, test claims below training P90 contributed a signed −$47,318,710.85, and claims at or above training P99 contributed −$1,420,202,968.95. The three signed totals reconcile to the whole-cohort error of −$3,208,551,251.20. Among the 1,522 extreme test claims the MLP underpredicted 1,522 (100.00%) and Gamma underpredicted 1,522 (100.00%). These extremes accounted for 89.05% of MLP test SSE and 88.60% of Gamma test SSE. Aggregate totals can conceal offsetting signed errors among severity bands. [All severity diagnostics](results/band_diagnostics.csv)

| Period     | Observed band    | Records   | ΔSSE ($² billions)   | ΔSSE / period n ($² millions)   |
|:-----------|:-----------------|:----------|:---------------------|:--------------------------------|
| validation | Below P90        | 7,178     | -282.898             | -36.246                         |
| validation | P90 to below P99 | 589       | 477.245              | 61.146                          |
| validation | P99 and above    | 38        | -1087.910            | -139.386                        |
| test       | Below P90        | 33,295    | -172.195             | -3.710                          |
| test       | P90 to below P99 | 11,597    | 9123.725             | 196.573                         |
| test       | P99 and above    | 1,522     | -55207.767           | -1189.464                       |

Each row sums Gamma squared error minus MLP squared error on exactly the same claims. A positive entry favors the MLP. Dividing by the entire period’s record count gives additive contributions to the MSE difference. In validation, the largest absolute contribution came from the p99 and above band. Its signed contribution of -1,087.91 billion squared dollars favored Gamma. Across all three bands the difference was -893.56 billion squared dollars. In test, the largest absolute contribution came from the p99 and above band. Its signed contribution of -55,207.77 billion squared dollars favored Gamma. Across all three bands the difference was -46,256.24 billion squared dollars. Claims at or above the fixed P99 threshold made up 0.49% of validation and 3.28% of test records. The MLP improved on Gamma in the P90–P99 band by 9.12 trillion squared dollars. The top band more than erased that gain, adding 55.21 trillion squared dollars of neural error relative to Gamma. [Full-precision paired contributions](results/paired_band_contributions.csv)

![Signed contributions to the Gamma–MLP error difference](figures/03_tail_contributions.png)

*Figure 3. Bars to the right indicate lower squared error for the MLP. Bars to the left indicate lower squared error for Gamma. Each panel’s three signed bars sum to its overall MSE difference.*

### Calibration and changing conditions

Each model’s training predictions define up to ten ascending risk bins using empirical quantiles. Duplicate cuts collapse and ties enter one bin. Frozen boundaries with open-ended extremes assign validation and test claims without recalculating quantiles. OLS and Gamma reuse the Section 3 boundaries. MLP uses the identical algorithm on its frozen training predictions. As the risk score and cutpoints differ by model, the kth bin can contain different claim IDs across models. Each observed/predicted pair within a bin uses the same records. Counts under the ticks show the composition of each period.

![Observed and predicted mean payments by training-defined bin](figures/04_calibration.png)

*Figure 4. Observed and predicted mean payments in the same model-specific bin. The shared vertical scale permits dollar comparisons across panels. The highest occupied test bins are quantified below.*

| Model   | Highest occupied bin   | Records   | Predicted mean   | Observed mean   | Mean signed error   |
|:--------|:-----------------------|:----------|:-----------------|:----------------|:--------------------|
| OLS     | 10                     | 1,891     | $154,445.12      | $663,847.90     | −$509,402.78        |
| Gamma   | 10                     | 4,558     | $81,305.04       | $428,157.14     | −$346,852.10        |
| MLP     | 10                     | 3,415     | $80,452.20       | $505,406.05     | −$424,953.85        |

In its highest occupied test bin, Gamma underpredicted mean payment by $346,852.10. In its highest occupied test bin, MLP underpredicted mean payment by $424,953.85. These groups are defined by predicted risk. The P99 comparison selects by observed payment and answers a different question. [All calibration intervals, counts and means](results/calibration.csv)

**Paired results by loss year**

| Period     | Loss year   | Records   | OLS RMSE    | OLS bias    | Gamma RMSE   | Gamma bias   | MLP RMSE    | MLP bias    |
|:-----------|:------------|:----------|:------------|:------------|:-------------|:-------------|:------------|:------------|
| validation | 2019        | 582       | $88,550.02  | $563.21     | $88,230.44   | $7,552.59    | $91,855.55  | −$2,042.69  |
| validation | 2020        | 7,223     | $74,756.54  | $22,431.75  | $64,442.43   | $3,423.52    | $64,991.80  | $5,700.35   |
| test       | 2021        | 441       | $66,457.81  | $9,554.66   | $58,027.63   | $4,909.43    | $54,825.08  | $4,808.79   |
| test       | 2022        | 37,586    | $282,265.58 | −$86,404.78 | $287,245.10  | −$80,401.61  | $289,347.26 | −$78,882.13 |
| test       | 2023        | 8,387     | $80,452.72  | −$34,240.22 | $80,679.91   | −$26,117.66  | $81,311.32  | −$29,308.25 |

**Paired results by corrected occupancy group**

| Period     | Occupancy group   | Records   | OLS RMSE    | OLS bias    | Gamma RMSE   | Gamma bias   | MLP RMSE    | MLP bias    |
|:-----------|:------------------|:----------|:------------|:------------|:-------------|:-------------|:------------|:------------|
| validation | Nonresidential    | 559       | $121,772.35 | $5,845.21   | $126,620.68  | −$39,016.93  | $126,048.70 | −$36,769.32 |
| validation | Residential       | 7,246     | $71,110.06  | $21,954.85  | $59,397.30   | $7,029.28    | $60,518.65  | $8,354.79   |
| test       | Nonresidential    | 2,432     | $161,347.65 | −$61,940.68 | $176,608.93  | −$85,245.40  | $174,332.25 | −$81,409.03 |
| test       | Residential       | 43,982    | $260,627.12 | −$76,848.02 | $264,690.84  | −$68,926.88  | $266,752.94 | −$68,449.92 |

The MLP achieved lower RMSE than Gamma in 1 of 3 test years. The annual signed Gamma-minus-MLP difference ranged from −$2,102.17 in 2022 to $3,202.54 in 2021. The largest test occupancy group, residential, accounted for 94.8% of claims. The pooled comparison therefore gives this group considerable weight. The 2022 loss year supplied 37,586 of 46,414 test claims (80.98%), so cohort scores reflect that year disproportionately. Every displayed group had at least 30 claims. Storm mix, geography and claims administration can change across periods. Public claim IDs cannot establish property-level independence across events, and the retrospective extract does not establish predictor availability at first notification. Subgroup and tail differences are descriptive. [Full subgroup scores and denominators](results/subgroups.csv)

### Does the test gain warrant the added complexity?

| Model   | Parameters   | Selected fit (s)   | Family search (s)   | Extra seeds (s)   | Test prediction (s)   |
|:--------|:-------------|:-------------------|:--------------------|:------------------|:----------------------|
| OLS     | 109          | 7.023              | 7.023               | 0                 | 0.008874              |
| Gamma   | 109          | 2.104              | 15.83               | 0                 | 0.007282              |
| MLP     | 1,281        | 18.47              | 289.1               | 50.49             | 0.03207               |

Timings are elapsed seconds on the same Intel(R) Core(TM) i3-1000NG4 CPU @ 1.10GHz host. The neural run used 1 PyTorch compute thread. Section 3 recorded a 4-thread setting for conventional fitting. A selected fit is included in its family’s search time. Neural search covers eight fits, and the extra-seed time covers two additional fits. Each test inference used one CPU thread and covered the common cohort. The OLS and Gamma timers cover their wrappers’ raw predictions. MLP timing includes batched forward passes and conversion to raw dollars. File loading and report generation are outside these prediction timings. Timing includes implementation-specific overhead and depends on library and thread settings. [Measured complexity](results/complexity.csv)

OLS is preferred for this cohort under the prespecified criterion. Its test RMSE was $4,433.79 lower than Gamma’s and $6,337.40 lower than the network’s. Gamma had the lowest test MAE, $92,313.12. Projected OLS had MAE of $92,576.59 and predicted 35.8% of observed dollars. Its ranking on squared error therefore does not imply the best absolute or aggregate errors. The MLP had MAE of $92,415.05. Its net signed error was −$3,208,551,251.20 against Gamma’s −$3,238,858,841.79. The MLP estimated 1,281 weights and biases and required 289.12 seconds for its eight primary fits. Gamma used 109 coefficients including its intercept and 15.83 seconds for its family search. Model form, regularization, optimization and encoding change together in this comparison. A performance difference cannot isolate the contribution of depth or a specific interaction.

Executed analysis notebook (local artifact) · [Saved neural checkpoint](winner.pt) · [Final joint scores](final/final_scores.csv)
