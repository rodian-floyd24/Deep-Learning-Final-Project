# Florida loss-year follow-up

This evaluation checks whether the original frozen Florida severity models compare differently across loss years. It applies the original OLS, Gamma GLM and MLP without refitting. The three models use the same claim records within each row. Dollar amounts use the original project’s 2025-dollar convention.

The 2021–2023 rows break down the existing Section 4 test. The 2024 records were out of time for these three particular models. The project had previously used this extract to evaluate the separate rainfall study. Neither the 2024 outcomes nor any 2025 loss records enter fitting or tuning here.

The primary 2024 cohort has a positive observed building payment, a valid opening date and at least 24 calendar months between opening and the November 16, 2026 extract. This procedure measures observed payments as of that extract. It cannot establish the payment on the date the window closed or the ultimate payout. The reported event subsets use FEMA’s recorded Helene and Milton designations. Both events were absent from original fitted, validation and test records. Maturity restricts which claims from each event can enter this analysis.

This is a retrospective comparison. The original coverage feature uses the loss-year annual CPI. The final value of that CPI may have been unavailable at intake. The public snapshot supplies property fields as published and does not identify their value at claim opening. A claim record ID provides alignment across arrays. Property-level grouping requires a stable property identifier in a separately authorized data source.

## Results

| Loss year | Claims | OLS RMSE | Gamma RMSE | MLP RMSE |
| --- | ---: | ---: | ---: | ---: |
| 2021 | 441 | $66,458 | $58,028 | **$54,825** |
| 2022 | 37,586 | **$282,266** | $287,245 | $289,347 |
| 2023 | 8,387 | **$80,453** | $80,680 | $81,311 |
| 2024, 24 months from opening | 64,826 | **$169,919** | $171,020 | $173,711 |

The original test’s 2022 cohort supplied **80.98%** of its claims. OLS had the lowest overall RMSE even with equal weight per year across 2021–2023. In the sensitivity that omits 2022, Gamma narrowly led OLS by **$111** ($79,701 versus $79,812). The MLP led only in the 441-claim 2021 group.

The 2024 maturity filter retained 64,826 of 66,739 positive claims, including **46,778 from Helene**, **15,312 from Milton** and **2,736 without an event designation**. OLS led both named events and the equal-storm comparison, with an equal-storm RMSE of $151,629 versus $152,506 for Gamma and $154,694 for the MLP.

For 2024 as a whole, Gamma had the smallest mean absolute error ($81,060) and predicted closest to the total paid. It predicted **$3.227 billion of the $7.055 billion** observed in the 2024 mature cohort. Against that same total, OLS predicted $2.771 billion and the MLP predicted $3.088 billion.

![Model RMSE by loss year](rmse_by_loss_year.png)

## Reproduce

From the project root:

```sh
python3 section4_prospective/florida/evaluate.py
python3 section4_prospective/florida/plot_scores.py
```

The script verifies the original model and source hashes, writes 2024 predictions before loading the payments, and independently reproduces the original test predictions. It then writes the [model scores](scores.csv), [maturity counts](maturity_2024.csv) and [reproduction receipt](receipt.json) from the [frozen protocol](protocol.json).

For equal-year or equal-storm RMSE, average the group's mean squared error with equal weight, then take the square root. The dollar totals in those rows are direct sums across claims. Claim weighting and equal-group weighting use distinct denominators. The 2024 outcomes use a stricter maturity rule than the original test, so the report does not merge them into a single four-year comparison.
