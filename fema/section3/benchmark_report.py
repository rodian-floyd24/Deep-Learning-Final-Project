"""Build the Section 3 paper, executed results notebook and Section 4 handoff.

Presentation reads the frozen development run. It never loads held-out targets,
changes a fitted estimator, or repeats the hyperparameter search.
"""
import base64
from dataclasses import dataclass
import json
from pathlib import Path
import shlex

import markdown
import nbformat
from nbclient import NotebookClient
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup


FIGURES = [
    ("01_model_comparison.png", "Training and validation RMSE and MAE by conventional model family"),
    ("02_observed_predicted.png", "Validation observed payments against projected predictions"),
    ("03_residuals.png", "Validation residuals against projected payments"),
    ("04_calibration.png", "Observed and predicted validation means in training-defined prediction bins"),
    ("05_tail_error.png", "Validation squared-error contributions from mutually exclusive severity bands"),
]
NAMES = {"B0": "Training mean", "B1": "OLS with nonnegative projection", "B2": "Ridge",
         "B3": "Gamma GLM", "B4": "Histogram gradient boosting"}


@dataclass
class Run:
    root: Path
    freeze: dict
    config: dict
    families: pd.DataFrame
    candidates: list
    thresholds: dict
    tail: pd.DataFrame
    calibration: pd.DataFrame
    subgroups: pd.DataFrame
    errors: pd.DataFrame

    @property
    def winner(self):
        selected = self.families[self.families.candidate_id == self.freeze["overall_candidate_id"]]
        if len(selected) != 1 or selected.iloc[0].status != "eligible":
            raise ValueError("The frozen selection disagrees with the family comparison")
        return selected.iloc[0]


def read_run(path):
    """Read completed train/validation artifacts for report and notebook."""
    path = Path(path).resolve()
    results = path / "results"
    def read_json(p):
        return json.loads(p.read_text(encoding="utf-8"))
    run = Run(
        path, read_json(path / "benchmark_freeze.json"), read_json(path / "benchmark_config.json"),
        pd.read_csv(results / "family_comparison.csv", float_precision="round_trip"),
        read_json(results / "candidate_results.json"), read_json(results / "tail_thresholds.json"),
        pd.read_csv(results / "tail_diagnostics.csv"), pd.read_csv(results / "calibration_bins.csv"),
        pd.read_csv(results / "validation_subgroups.csv", dtype={"group_value": str}),
        pd.read_parquet(results / "validation_errors.parquet",
                        columns=["family", "candidate_id", "id", "observed", "prediction", "residual"]),
    )
    if run.freeze["test_evaluated"] is not False:
        raise ValueError("Expected a development-only freeze")
    if len(run.candidates) != 21 or len(set(r["candidate_id"] for r in run.candidates)) != 21:
        raise ValueError("Report requires all 21 distinct candidates in the attempt ledger")
    return run


def usd(value):
    if pd.isna(value):
        return "—"
    return f"{'−' if value < 0 else ''}${abs(value):,.2f}"


def num(value, precision=3):
    return "—" if pd.isna(value) else f"{value:,.{precision}f}"


def pct(value):
    return "—" if pd.isna(value) else f"{value:,.2f}%"


def settings(row):
    if row.status != "eligible":
        return "Unavailable"
    p = json.loads(row.parameters) if isinstance(row.parameters, str) else row.parameters
    if row.family == "B0":
        return "Training mean"
    if row.family == "B1":
        return "Intercept, unconstrained"
    if row.family == "B2":
        return f"λ={row.ridge_lambda:g}, α={row.ridge_alpha:g}"
    if row.family == "B3":
        return f"α={p['alpha']:g}, log link"
    return f"Rate {p['learning_rate']:g}, {p['max_leaf_nodes']} leaves, {p['max_iter']} rounds"


def family_table(run):
    rows = []
    for _, m in run.families.sort_values("family").iterrows():
        rows.append({
            "Family": NAMES[m.family], "Selected settings": settings(m),
            "Train RMSE": usd(m.train_rmse), "Val RMSE": usd(m.validation_rmse),
            "Val MAE": usd(m.validation_mae), "Val R²": num(m.validation_r2),
            "Val bias": usd(m.validation_bias), "Val ratio": num(m.validation_aggregate_ratio),
            "Fit (s)": num(m.fit_seconds, 3),
        })
    return pd.DataFrame(rows)


def differences_table(run):
    return pd.DataFrame([
        {"Family": NAMES[m.family], "Gain vs mean": usd(m.rmse_improvement_vs_dummy),
         "Gain vs mean (%)": pct(m.rmse_improvement_pct_vs_dummy),
         "Gain vs OLS": usd(m.rmse_improvement_vs_ols),
         "Gain vs OLS (%)": pct(m.rmse_improvement_pct_vs_ols),
         "Predict train (s)": num(m.train_predict_seconds, 3),
         "Predict val (s)": num(m.validation_predict_seconds, 4)}
        for m in run.families.sort_values("family").itertuples()
    ])


def raw_table(run):
    return pd.DataFrame([
        {"Family": NAMES[m.family], "Negative raw": int(m.validation_negative_count),
         "Fraction negative": pct(m.validation_negative_fraction * 100),
         "Raw minimum": usd(m.validation_raw_minimum), "Raw RMSE": usd(m.validation_raw_rmse),
         "Projected RMSE": usd(m.validation_rmse), "Raw MAE": usd(m.validation_raw_mae),
         "Projected MAE": usd(m.validation_mae)}
        for m in run.families.sort_values("family").itertuples() if m.status == "eligible"
    ])


def tail_table(run):
    t = run.tail[(run.tail.candidate_id == run.winner.candidate_id) & (run.tail.scope == "cumulative")]
    return pd.DataFrame([
        {"Validation payment": "At or above training " + r.band[-3:].upper(),
         "Threshold": usd(r.lower_inclusive), "Records": f"{r.n:,}", "RMSE": usd(r.rmse),
         "MAE": usd(r.mae), "Signed bias": usd(r.bias), "Share of total SSE": pct(100 * r.sse_share)}
        for r in t.sort_values("lower_inclusive").itertuples()
    ])


def subgroup_table(run):
    s = run.subgroups[run.subgroups.candidate_id.eq(run.winner.candidate_id)]
    s = s[s.group_field.isin(["loss_year", "occupancy_group"])]
    return pd.DataFrame([
        {"Group": "Loss year" if r.group_field == "loss_year" else "Occupancy", "Level": r.group_value,
         "Records": f"{r.n:,}", "RMSE": usd(r.rmse), "MAE": usd(r.mae),
         "Signed bias": usd(r.bias), "Aggregate ratio": num(r.aggregate_ratio),
         "Sparse (<30)": "Yes" if r.n < 30 else "No"}
        for r in s.itertuples()
    ])


def mdtable(df):
    return df.to_markdown(index=False, disable_numparse=True)


def fig(i, caption):
    name, alt = FIGURES[i-1]
    return f"![{alt}](figures/{name})\n\n*Figure {i}. {caption}*"


def fits_text(run):
    failures = [r for r in run.candidates if r["status"] != "eligible"]
    retries = [r for r in run.candidates if len(r.get("attempts", [])) > 1]
    total_fit = sum(float(r["fit_seconds"]) for r in run.candidates if pd.notna(r.get("fit_seconds")))
    gamma_rows = [r for r in run.candidates if r["family"] == "B3"]
    gamma_solvers = sorted({r["parameters"]["solver"] for r in gamma_rows})
    note = (f"The run attempted all {len(run.candidates)} configurations. "
            f"{len(run.candidates)-len(failures)} were eligible. The four Gamma fits used "
            f"{', '.join(gamma_solvers)}. The ledger records {len(retries)} convergence retries "
            f"and {total_fit:,.2f} seconds of summed candidate fitting time. "
            "The fit time in the family table applies to the retained candidate.")
    converged = [(r["parameters"]["alpha"], r["attempts"][-1].get("iterations"))
                 for r in gamma_rows if r["status"] == "eligible"]
    if converged and all(iters is not None for _, iters in converged):
        details = ", ".join(f"α={alpha:g} ({iters})" for alpha, iters in converged)
        note += f" Iterations for the converged Gamma fits were {details}."
    if retries:
        note += " Retried candidates were " + ", ".join(r["candidate_id"] for r in retries) + "."
    if failures:
        note += " Ineligible candidates were " + ". ".join(
            f"{r['candidate_id']} ({r['failure_reason']})" for r in failures) + "."
    failed_families = run.families[run.families.status != "eligible"]
    if len(failed_families):
        note += " Families without an eligible model were " + ", ".join(failed_families.family) + "."
    return note


def selected_interpretation(run):
    w = run.winner
    eligible = run.families.loc[run.families.status.eq("eligible")].set_index("family")
    lowest_mae = eligible.sort_values(["validation_mae", "candidate_id"]).iloc[0]
    point = (f"{NAMES[w.family]} ({w.candidate_id}) had the lowest validation RMSE, "
             f"**{usd(w.validation_rmse)}**, with MAE **{usd(w.validation_mae)}**.")
    if w.family not in {"B0", "B1"} and {"B0", "B1"} <= set(eligible.index):
        point += (f" RMSE fell by {usd(w.rmse_improvement_vs_dummy)} ({pct(w.rmse_improvement_pct_vs_dummy)}) "
                  f"against the training mean and {usd(w.rmse_improvement_vs_ols)} "
                  f"({pct(w.rmse_improvement_pct_vs_ols)}) against OLS.")
    if lowest_mae.candidate_id != w.candidate_id:
        point += f" {NAMES[lowest_mae.name]} had the smallest MAE ({usd(lowest_mae.validation_mae)})."
    point += (f" The selected model predicted {pct(w.validation_aggregate_ratio*100)} of observed validation "
              f"dollars, with a signed mean error of {usd(w.validation_bias)} per record.")
    if {"B0", "B1", "B4"} <= set(eligible.index):
        mean, ols, boost = eligible.loc["B0"], eligible.loc["B1"], eligible.loc["B4"]
        point += (f"\n\nOLS lowered training RMSE from {usd(mean.train_rmse)} for the mean to "
                  f"{usd(ols.train_rmse)}. On validation, the same two procedures scored "
                  f"{usd(mean.validation_rmse)} and {usd(ols.validation_rmse)}, respectively. "
                  f"The tree ensemble scored {usd(boost.train_rmse)} in training and "
                  f"{usd(boost.validation_rmse)} in validation. The constant predictor itself had "
                  f"different errors across periods, so comparing model ranks within each period is "
                  f"more informative here than treating the raw train–validation gap as a measure "
                  f"of overfitting.")
    return point


def error_interpretation(run):
    w = run.winner
    e = run.errors[run.errors.candidate_id == w.candidate_id]
    if e.id.duplicated().any() or len(e) != run.config["split_contract"]["validation"]["rows"]:
        raise ValueError("Selected validation predictions do not identify the expected cohort")
    above = int((e.residual > 0).sum())
    paired = (f"For {NAMES[w.family]}, {above:,} of {len(e):,} validation payments "
              f"({pct(100*above/len(e))}) exceeded the prediction. Points above the identity line "
              "indicate underprediction. The stored comparisons use all payments in 2025 dollars.")
    ols = run.errors[run.errors.family == "B1"].set_index("id")
    if not ols.empty and w.family != "B1":
        s = e.set_index("id")
        if not s.index.equals(ols.index) or not np.array_equal(s.observed, ols.observed):
            raise ValueError("OLS and selected validation errors must be identically ordered for this comparison")
        better = int((s.residual.abs() < ols.residual.abs()).sum())
        paired += (f" Comparing the same IDs, the selected model had a smaller absolute error than OLS "
                   f"on {better:,} records ({pct(100*better/len(s))}).")
    top = run.tail[(run.tail.candidate_id == w.candidate_id) &
                   (run.tail.scope == "cumulative") & (run.tail.band == "at_or_above_p99")].iloc[0]
    residuals = ("Residuals are observed minus predicted dollars. Positive residuals lie above the zero line. "
                 "Signed bias in the tables reverses that sign. ")
    if top.n:
        residuals += (f"For the {top.n:,} validation payments at or above the training P99, "
                      f"the average residual was {usd(-top.bias)}. This group is defined using the realized "
                      "amount, so its residuals describe the missed dollars after the event.")
    else:
        residuals += "No validation payments reached the training P99 threshold."
    bins = run.calibration[run.calibration.candidate_id.eq(w.candidate_id) & run.calibration.n.gt(0)]
    high = bins.sort_values("bin").iloc[-1]
    calibration = (f"The selected model has {len(bins)} populated validation bins. In its highest populated "
                   f"prediction bin ({int(high.n):,} records), the mean predicted payment was "
                   f"{usd(high.predicted_mean)} and the mean observed payment was {usd(high.observed_mean)}. "
                   "A gap between these means measures error for claims grouped by a prediction available "
                   "before seeing their payments. Bin means are descriptive, particularly for sparse bins.")
    threshold = (f"The training payment thresholds were {usd(run.thresholds['p90'])} (P90) and "
                 f"{usd(run.thresholds['p99'])} (P99). The two cumulative rows overlap. The stacked figure "
                 "instead partitions total validation squared error into three disjoint bands. ")
    if top.n:
        threshold += (f"The upper band contained {pct(100*top.n/len(e))} of validation records and "
                      f"accounted for {pct(100*top.sse_share)} of the selected model’s squared error.")
    band_metrics = run.tail[run.tail.scope.eq("exclusive")].set_index(["family", "band"])
    needed = {(family, band) for family in ["B0", "B1", "B4", w.family]
              for band in ["below_p90", "at_or_above_p99"]}
    if needed <= set(band_metrics.index):
        low = band_metrics.xs("below_p90", level="band")
        high = band_metrics.xs("at_or_above_p99", level="band")
        if high.loc["B1", "rmse"] < high.loc["B0", "rmse"] and low.loc["B1", "rmse"] > low.loc["B0", "rmse"]:
            threshold += (f"\n\nOLS improved on the training mean in the P99 tail "
                          f"({usd(high.loc['B1','rmse'])} versus {usd(high.loc['B0','rmse'])} RMSE). "
                          f"Across the {int(low.loc['B1','n']):,} records below training P90, however, "
                          f"OLS had signed bias of {usd(low.loc['B1','bias'])} and RMSE of "
                          f"{usd(low.loc['B1','rmse'])}, compared with {usd(low.loc['B0','rmse'])} "
                          f"RMSE for the training mean.")
        if w.family != "B4" and high.loc["B4", "rmse"] < high.loc[w.family, "rmse"] and low.loc["B4", "rmse"] > low.loc[w.family, "rmse"]:
            threshold += (f" Boosting also had lower P99-tail RMSE than {NAMES[w.family]} "
                          f"({usd(high.loc['B4','rmse'])} versus {usd(high.loc[w.family,'rmse'])}), "
                          f"but had much larger errors across the more numerous below-P90 payments "
                          f"({usd(low.loc['B4','rmse'])} versus {usd(low.loc[w.family,'rmse'])} RMSE). "
                          "Those records explain why better prediction of the largest payments coexisted "
                          "with worse overall validation RMSE.")
    county = run.subgroups[run.subgroups.candidate_id.eq(w.candidate_id) & run.subgroups.group_field.eq("countyCode")]
    sparse = county[county.n < 30]
    group = (f"The county breakdown contains {len(county)} recorded levels. {len(sparse)} have fewer than "
             f"30 records and together cover {int(sparse.n.sum()):,} observations. The tables preserve "
             "missing metadata as a separate level when present. The full county table includes counts, "
             "sparse flags and reasons for undefined metrics.")
    years = run.subgroups[run.subgroups.candidate_id.eq(w.candidate_id) &
                         run.subgroups.group_field.eq("loss_year")].set_index("group_value")
    if {"2019", "2020"} <= set(years.index):
        group = (f"For the selected model, aggregate predicted payments were "
                 f"{pct(100*years.loc['2019', 'aggregate_ratio'])} of observed payments in 2019 and "
                 f"{pct(100*years.loc['2020', 'aggregate_ratio'])} in 2020. " + group)
    occupancy = run.subgroups[run.subgroups.candidate_id.eq(w.candidate_id) &
                              run.subgroups.group_field.eq("occupancy_group")].set_index("group_value")
    if {"residential", "nonresidential"} <= set(occupancy.index) and occupancy.n.min() >= 30:
        group += (f" The aggregate result also masks differences by occupancy. It predicted "
                  f"{pct(100*occupancy.loc['residential','aggregate_ratio'])} of observed residential "
                  f"dollars and {pct(100*occupancy.loc['nonresidential','aggregate_ratio'])} of "
                  "observed nonresidential dollars.")
    return paired, residuals, calibration, threshold, group


def report_text(run, project_root):
    w = run.winner
    cfg = run.config
    year_occupancy = subgroup_table(run)
    paired, residuals, calibration, threshold, group = error_interpretation(run)
    available = set(run.families.loc[run.families.status.eq("eligible"), "family"])
    if "B1" not in available:
        next_comparison = (f"The named OLS baseline was unavailable. Section 4 will report this status and "
                           f"compare the frozen MLP with the selected conventional procedure, {NAMES[w.family]} "
                           f"({w.candidate_id}).")
    elif w.family == "B1":
        next_comparison = "OLS serves as both the named baseline and the selected conventional model for Section 4."
    else:
        next_comparison = (f"Section 4 will compare its frozen neural procedure against both OLS and "
                           f"{NAMES[w.family]} ({w.candidate_id}).")
    audit = json.loads((run.root / "verification/design.json").read_text(encoding="utf-8"))
    mean = pd.read_parquet(run.root / "predictions/train.parquet", columns=["observed"],
                           filters=[("family", "==", w.family)]).observed.mean()
    return f"""# 3. Benchmark model

**Ray Odian · Florida NFIP building-payment severity · Model development**

## 3.1 Purpose and baseline rationale

The prediction unit is one published Florida NFIP claim record with an observed, finite, positive building payment. The response is that building payment in constant 2025 US dollars. The estimand is the conditional mean of the payment given nine building and coverage predictors, within this restricted cohort. Positive-payment severity has a different denominator from premiums, flood occurrence or loss per insured property. Timing and claim development limit interpretation to the retrospective extract.

Ordinary least squares (OLS) supplies the named course benchmark. The training mean measures how much accuracy the fitted predictors add over one constant prediction. Ridge tests shrinkage in the same linear representation. A log-link Gamma GLM models a positive conditional mean. Histogram gradient boosting allows nonlinearities and interactions among the same inputs. *Deep Learning Final Project Guidelines.pdf*, §§3–4, calls for an evaluated conventional baseline and an eventual comparison with a deep learning model on separate training, validation and test data. The additional estimators and their grids are project choices.

Salas et al. found that XGBoost led the comparison across 11 high-claim counties. Only XGBoost entered their later-year window experiments. Their coastal R² of 0.807 describes distribution agreement after bias correction. Here, the tree challenger is a histogram-based estimator and the score concerns individual records. In French motor severity data, Holvoet et al.’s Table 12 gives ordinary boosting lower deviance than both GLM-based neural hybrids on five of six folds. These results motivate a nonlinear conventional challenger alongside OLS. [Salas et al., Eq. 19 and §§6.1–6.4](https://arxiv.org/html/2212.08660v1#S6.SS1) · [Holvoet et al., Tables 12–13](https://arxiv.org/pdf/2310.12671v4#page=44)

Delong et al. scored a conditional Gamma mixture by validation log likelihood on French motor claims. Their extreme-tail result came from a separate simulation. The single-mean Gamma GLM below addresses a different question and is assessed in dollars. *IDC_6200_Slides_1 (1).pdf*, pp. 2 and 8, distinguishes the response distribution, linear predictor and link function. A skewed marginal payment distribution alone cannot establish a conditional Gamma law. [Delong et al., §3.2, Fig. 3.7 and §4](https://lukaszdelong.pl/wp-content/uploads/2021/04/Gamma_MDN.pdf#page=30)

## 3.2 Inputs and evaluation design

The verified Section 1 release contains 153,051 eligible records. The 2000–2018 training set has 98,832 records and the 2019–2020 validation set has 7,805. The 46,414 records from 2021–2023 are reserved for the final comparison. Release verification replayed both saved preprocessors on every split, reproducing all six input matrices bit for bit. The release verifier recorded 161 passes and two design limitations. Its test-file access concerned integrity. This analysis scored training and validation records only. [Freeze manifest](benchmark_freeze.json)

The classical design has 108 ordered columns from building age, inflation-adjusted building coverage (log-transformed), occupancy group, rated flood zone, county, floor code, elevated-building indicator, basement/enclosure/crawlspace type and post-FIRM status. Reference categories, train-fitted scaling and imputation, missingness indicators, rare groups and unsupported-category handling come directly from Section 1. The common occupancy grouping covers 31,742 newer-code test records. Dates, IDs, event identifiers and payment-administration fields stay outside the predictor matrix. County enters through its existing encoded columns. Its audit field identifies subgroups later in this report.

The training design with an intercept has rank {int(audit['rank_with_intercept'])} of {int(audit['columns_with_intercept'])} and a condition number of {audit['condition_number_with_intercept']:.2f}. The classical estimators that require an intercept fit their own. *Week 3 optimization algorithms.pptx*, slides 2–3, motivates input normalization. Here the release fixes the training-based numeric scaling. Splits remain chronological throughout, following the separate development and test roles in *Week 2 part 2 regularization.pptx*, slides 2–5.

Every record has weight one. The common scored prediction is the greater of zero and the finite raw dollar prediction. For a positive payment, replacing a negative prediction by zero reduces both absolute and squared error. Predictions retain full precision and may exceed coverage. Model selection minimizes validation RMSE. RMSE emphasizes large errors and aligns with squared-error training for the conditional mean. MAE measures error on the original dollar scale with less weight on extreme discrepancies. R² uses the mean of the evaluated split in its denominator and can be negative. Signed bias is mean predicted minus observed dollars. The aggregate ratio divides the predicted total by the observed total on those same rows.

## 3.3 Training and selection

The pre-fit specification fixed 21 configurations, seed 42 and a CPU thread limit of {cfg['threads']}. Parameter estimates such as the OLS coefficients use training records. Hyperparameters such as the Ridge penalty and tree count are selected using validation RMSE. The search used the prescribed chronological validation window without additional cross-validation. Full-precision validation RMSE followed by candidate ID determined the winner within each family and overall. Each retained estimator remains fitted to the original training rows. [Frozen specification](benchmark_config.json) · [Complete candidate and attempt ledger](results/candidate_results.json)

| Family | Training objective and fixed search |
|---|---|
| Training mean | One fit. Predict the training target mean, {usd(mean)}, for every record. The validation mean only enters the validation R² denominator. |
| OLS | One fit. Minimize summed squared dollar errors with a free intercept and unconstrained coefficients. Score OLS with nonnegative projection. |
| Ridge | Seven SVD fits. Minimize mean squared error plus λ times the sum of squared coefficients, leaving the intercept free. λ ranged from 0.000001 to 1 in powers of ten. The estimator uses α = 98,832 × λ because its objective sums the squared errors. This penalty acts in the frozen encoded units and depends on the reference coding. |
| Gamma GLM | Four fits with α of 0, 0.01, 0.1 and 1 applied directly. The log link gives a positive mean with log μ = intercept + Xβ. Fit the dollar target divided by its training mean and multiply the prediction by that mean before scoring. The scaling shifts the unpenalized intercept. The optimization uses Gamma deviance with a penalty where α is positive. |
| Histogram gradient boosting | Eight squared-error fits from the Cartesian product of learning rates 0.05 and 0.1, maximum leaves 15 and 31, and 100 and 300 iterations. The minimum leaf size is 100, L2 penalty zero, and every encoded feature is numeric. Internal early stopping is disabled to preserve the specified validation period. |

For Gamma, the predeclared tolerance is 10⁻⁸ and the initial iteration cap is 2,000. A convergence-only retry permits 5,000 iterations at the same penalty and tolerance. Failed or nonfinite fits remain in the ledger and are ineligible for selection. {fits_text(run)}

Implementation follows scikit-learn 1.7.2. [OLS](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LinearRegression.html) · [Ridge](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.Ridge.html) · [GammaRegressor](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.GammaRegressor.html) · [Histogram gradient boosting](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)

## 3.4 Development results

{selected_interpretation(run)}

{mdtable(family_table(run))}

*Table 1. Family winners on identical rows. Error and bias are 2025 dollars. R² and aggregate ratios are unitless. Timing is specific to this environment. Full precision, candidate IDs and unavailable-family reasons are retained in the [family comparison](results/family_comparison.csv).*

{fig(1, "Training and validation scores by selected family. Differences between periods can reflect event mix and temporal shift as well as model fit.")}

{mdtable(differences_table(run))}

*Table 2. Validation RMSE improvement equals reference RMSE minus candidate RMSE. The percentage uses reference RMSE as its denominator. A negative value indicates a higher error.*

{mdtable(raw_table(run))}

*Table 3. Impact of the common zero floor on validation predictions. Counts and minima refer to raw predictions. Selection uses the projected scores. Training and validation diagnostics for every candidate are in the [candidate results](results/candidate_results.csv).*

## 3.5 Validation error analysis

{fig(2, "Observed and predicted payments on the same 7,805 validation records for OLS and the selected conventional procedure, where available.")}

{paired}

{fig(3, "Residuals use observed minus projected payment. The horizontal zero line indicates exact agreement.")}

{residuals}

{fig(4, "Validation calibration by projected-payment bins fixed from each retained model’s training predictions.")}

Training prediction quantiles defined approximately ten bins per model. Duplicate edges were merged and the outer edges cover the prediction range. The constant baseline has one bin. {calibration} [Bin means, edges and counts](results/calibration_bins.csv)

{fig(5, "Each bar partitions the family winner’s total validation squared error by training-defined observed-payment bands.")}

{threshold}

{mdtable(tail_table(run))}

*Table 4. Cumulative upper-tail validation diagnostics for the selected model. SSE denotes total squared error. These groups require observed outcomes and are available only retrospectively. [All families, cumulative and disjoint bands](results/tail_diagnostics.csv)*

{mdtable(year_occupancy)}

*Table 5. Selected model’s validation errors by loss year and by corrected occupancy. Each grouping covers the full validation set. Sparse groups have fewer than 30 records.*

{group} County- and year-specific differences describe realized errors during these two years. They do not identify an effect of location or event exposure. [Full subgroup results](results/validation_subgroups.csv)

## 3.6 Limitations and the final comparison

Validation selected the lowest RMSE among 21 configurations. Selection can make this estimate optimistic. Changes in storm mix or administrative practice can alter the relationship between covariates and payments across loss periods. Two validation years provide little information about temporal uncertainty. The published claim ID does not identify individual properties across losses, and catastrophe exposures can correlate record errors. The retrospective extract does not establish when each predictor value became available. Uncertainty intervals based on independent claim records and causal coefficient interpretations would require assumptions this design cannot substantiate.

{next_comparison} A difference in performance can reflect model form, regularization, optimization and representation. The nine underlying predictors are shared. The course notebook *Training_a_Deep_Neural_Network_with_Time_Series_Data_final.ipynb*, cells 19–22, illustrates a dense scalar-output regression model trained with squared error. Here each example is one claim record with 115 neural columns.

Two extensions have empirical motivation. FT-Transformer led many neural comparisons in a tabular benchmark, with tuned trees ahead on California Housing, Adult and Yahoo. In the later TabM benchmark, TabM-mini with piecewise-linear numerical embeddings had the strongest mean rank in the main comparison. Their benchmarks leave the Florida comparison open. [Gorishniy et al. (2021), Tables 1, 2 and 4](https://proceedings.neurips.cc/paper_files/paper/2021/file/9d86d83f925f2149e9edb0ac3b49229c-Paper.pdf#page=6) · [Gorishniy et al. (2025), Table 1 and Figs. 3–4](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=7)

**Test status.** Not evaluated — reserved for the final comparison. The course’s benchmark–neural comparison remains pending until the neural model and its selection procedure are frozen. [Section 4 handoff](section_4_handoff.md)

The source archive has SHA-256 `{run.freeze['release_sha256']}`. The audited literature review `FEMA_NFIP_Section_2_Literature_Review.md` has SHA-256 `{run.freeze['section2_sha256']}`. The pre-fit configuration has SHA-256 `{run.freeze['config_sha256']}`. [Freeze and ordered schema](benchmark_freeze.json)
"""


def handoff_text(run, project_root):
    w = run.winner
    f = run.freeze
    model_rows = []
    for family in dict.fromkeys(["B1", w.family]):
        row = run.families[run.families.family == family].iloc[0]
        if row.status == "eligible":
            model_rows.append({
                "Family": NAMES[family], "Candidate": row.candidate_id,
                "Validation RMSE (2025 USD)": repr(float(row.validation_rmse)),
                "Validation MAE (2025 USD)": repr(float(row.validation_mae)),
                "Saved wrapper": f"`{row.model_path}`",
            })
        else:
            model_rows.append({"Family": NAMES[family], "Candidate": "Unavailable",
                               "Validation RMSE (2025 USD)": "—", "Validation MAE (2025 USD)": "—",
                               "Saved wrapper": row.failure_reason})
    section_dir = project_root / "section3"
    command = ("python3 " + shlex.quote(str(section_dir / "final_comparison.py")) +
               " \\\n  --run " + shlex.quote(str(run.root)) +
               " \\\n  --release-root " + shlex.quote(str(run.config["release_root"])) +
               " \\\n  --neural-freeze /path/to/frozen/neural_freeze.json" +
               " \\\n  --neural-predictions /path/to/frozen/neural_test_predictions.parquet" +
               " \\\n  --neural-predict-seconds \"$MEASURED_NEURAL_PREDICT_SECONDS\"" +
               " \\\n  --output-dir /path/to/new/final_comparison")
    return f"""# Section 4 handoff

**The named baseline is OLS with nonnegative projection. The validation-selected conventional model is {NAMES[w.family]} ({w.candidate_id}).** The development run froze training-only models. The test comparison remains pending.

{mdtable(pd.DataFrame(model_rows))}

The values above are full-precision validation results for comparison during development. The selection criterion is projected dollar RMSE on the fixed validation IDs. Scores and training/prediction times for all eligible family winners are in [family_comparison.csv](results/family_comparison.csv). The [freeze manifest](benchmark_freeze.json) records candidate IDs, ordered features and model/configuration hashes. The [prediction files](predictions/) retain observed, raw and projected dollar values and record IDs for the two development splits.

## Build and select the neural procedure

1. Use the verified release with SHA-256 `{f['release_sha256']}` and its existing preprocessing. Align by the released order and IDs. Positive observed building payments in 2025 dollars are the target. Train on the 98,832 records from 2000–2018 and select with the 7,805 records from 2019–2020. Use the same nine predictors, including the corrected common occupancy grouping. Section 4 uses the 115-column neural matrix. The conventional models use the corresponding 108-column classical matrix and their saved intercept conventions.
2. Fit weights using training records only. Reserve validation for architecture, regularization, optimizer, stopping and other selection decisions. Freeze the architecture, hyperparameters, seed policy, stopping procedure, selected weights and selection decision before accessing test outcomes. Keep the training-only model for final scoring. Select seeds and any ensemble rule during development.
3. Use finite raw dollar predictions. Apply the shared floor at zero before calculating all primary metrics. Compare on equal record weights with dollar RMSE, MAE, split-relative R², signed bias (predicted minus observed), and the ratio of predicted to observed totals. Fix the tail cutoffs at training P90 {usd(run.thresholds['p90'])} and P99 {usd(run.thresholds['p99'])}. Retain negative raw counts/fractions and minima for interpretation. Residuals are observed minus projected prediction.
4. Freeze both sides before one final comparison on the same 46,414 records from 2021–2023. Require exactly the original test IDs in order. Evaluate OLS, the selected conventional procedure and the frozen MLP together. Compare validation and test performance, absolute and percentage RMSE gains, signed dollar errors, tail behavior, aggregate bias, fitting/prediction cost and model complexity. Describe whether any predictive gain justifies additional complexity. Treat the final test comparison as terminal for these procedures.

## Run the final comparison after freezing

The future evaluator takes a neural freeze JSON, a prediction Parquet and the measured neural inference time. The JSON identifies weights by a relative `model_path` and `model_sha256`, and records `release_sha256`, `benchmark_freeze_sha256`, `architecture`, `hyperparameters`, `seed_policy`, `stopping_procedure`, `selection_decision`, `training_seconds`, `parameter_count` and `frozen_utc`. Record `fit_partition` as `train`, `selection_partition` as `validation`, `test_evaluated` as false and `neural_columns` as 115. Compute `benchmark_freeze_sha256` from the exact [benchmark_freeze.json](benchmark_freeze.json) bytes.

After freezing, run the fixed neural model on the test features, time that inference, and write one row per released ID with columns `id` and `raw_prediction` in 2025 dollars before projection. Freeze the neural weights before generating these predictions. The scorer binds the supplied prediction file to its recorded hash. Include a `validation_metrics` object with `rmse` and `mae` in the neural freeze for the side-by-side development comparison. Replace the three future paths below with the frozen artifacts and new comparison directory. Supply the observed inference seconds in the shell variable. The conventional run and verified extraction paths are resolved for this run.

```sh
{command}
```

The evaluator writes `final_scores.csv`, `final_tails.csv` and `comparison_receipt.json` for the paired test comparison. Section 3 produced no test performance estimates. An executed joint evaluation is required to satisfy the course’s final comparison requirement.
"""


def render_html(text, root):
    doc = BeautifulSoup(markdown.markdown(text, extensions=["tables", "fenced_code"]), "html.parser")
    for img in doc.select("img[src]"):
        data = (root / img["src"]).read_bytes()
        img["src"] = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    for table in doc.select("table"):
        wrapper = doc.new_tag("div", attrs={"class": "table-scroll", "tabindex": "0"})
        table.wrap(wrapper)
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Section 3 · Benchmark model · Florida NFIP</title>
<style>
:root {color-scheme:light}
* {box-sizing:border-box}
body {margin:0;background:#f5f6f4;color:#192927;font:17px/1.62 Georgia,'Times New Roman',serif}
main {margin:0 auto;padding:3.6rem clamp(1.2rem,5vw,5rem);max-width:1160px;background:white}
h1,h2,h3,table,figcaption {font-family:system-ui,sans-serif}
h1 {font-size:clamp(2.3rem,5vw,3.4rem);line-height:1.1;color:#124340;margin:0 0 1rem}
h2 {margin:2.6rem 0 .8rem;border-top:1px solid #b9ccca;padding-top:1.25rem;color:#193d3b;line-height:1.28;font-size:1.45rem}
p {max-width:82ch;margin:.8rem 0}
p:has(img) {max-width:none}
img {display:block;max-width:100%;height:auto;margin:1.8rem auto .4rem}
.table-scroll {overflow:auto;margin:1.1rem 0 .35rem}
table {border-collapse:collapse;font-size:.82rem;font-variant-numeric:tabular-nums;line-height:1.4;width:100%}
th,td {padding:.55em .60em;border-bottom:1px solid #dce1df;text-align:left}
th {background:#e5efed;color:#163e3a;vertical-align:bottom}
td {vertical-align:top}
a {color:#075e67;text-underline-offset:.14em}
code {overflow-wrap:anywhere;background:#eff3f2;font-size:.82em}
p:has(>em:only-child) {font-size:.9rem;color:#394e4a}
@media print {body {background:white;color:black;font-size:10pt}main{max-width:none;padding:0}h2{break-after:avoid}.table-scroll{overflow:visible}img,table {break-inside:avoid}}
</style></head><body><main>""" + str(doc) + "</main></body></html>\n"


def _notebook(run, project_root):
    """Execute code cells in a new kernel with the completed run as cwd."""
    nbf = nbformat.v4
    cells = [nbf.new_markdown_cell(
        "# 3. Benchmark model\n\nRay Odian · Florida NFIP positive building-payment severity\n\n"
        "This notebook reads the frozen benchmark artifacts. The model-fitting entry point and run identity "
        "are recorded in the accompanying README and freeze manifest. All predictive results displayed here "
        "come from the training and validation periods.")]
    cells.append(nbf.new_code_cell(
        "import os, sys, json\nfrom pathlib import Path\nimport pandas as pd\n"
        "from IPython.display import Image, display, Markdown\n"
        "run_dir = Path(os.environ.get('SECTION3_RUN', Path.cwd())).resolve()\n"
        "source_dirs = [run_dir, *(p / 'section3' for p in (run_dir, *run_dir.parents)), "
        + repr(str(project_root / "section3")) + "]\n"
        "source = next(Path(p) for p in source_dirs if (Path(p) / 'benchmark_report.py').is_file())\n"
        "sys.path.insert(0, str(source))\n"
        "from benchmark_report import (read_run, family_table, differences_table, raw_table, tail_table, "
        "subgroup_table, fits_text, selected_interpretation, error_interpretation, FIGURES)\n"
        "run = read_run(run_dir)\n"
        "print('Archive SHA-256:', run.freeze['release_sha256'])\n"
        "print('Frozen config SHA-256:', run.freeze['config_sha256'])\n"
        "print('Final test evaluated:', run.freeze['test_evaluated'])"))
    cells.append(nbf.new_markdown_cell(
        "## Inputs and model selection\n\nEach record supplies nine retained structure and coverage predictors. "
        "The training period covers 2000–2018 (98,832 records), validation covers 2019–2020 (7,805), and "
        "46,414 test records from 2021–2023 are reserved for the joint evaluation. Targets are positive observed "
        "building payments in 2025 dollars. Reference coding yields 108 classical input columns. The Gamma "
        "model estimates a positive log-link mean, and the Ridge penalty conversion is α = n × λ. "
        "The 21 configurations were frozen before training. Validation selection uses full-precision RMSE after "
        "rejecting nonfinite predictions and projecting negative values to zero. Ties use candidate ID."))
    cells.append(nbf.new_code_cell(
        "candidates = pd.DataFrame(run.candidates)\n"
        "display(candidates[['candidate_id','family','status','fit_rows','fit_seconds',"
        "'train_rmse','validation_rmse','failure_reason']])\nprint(fits_text(run))"))
    cells.append(nbf.new_markdown_cell(
        "## Family winners\n\nThe B1 benchmark is OLS with nonnegative projection. Shrinkage, Gamma deviance "
        "and histogram boosting supply conventional comparisons. Positive bias indicates overprediction."))
    cells.append(nbf.new_code_cell(
        "display(family_table(run))\ndisplay(differences_table(run))\n"
        "print(selected_interpretation(run).replace('**', ''))\ndisplay(raw_table(run))"))
    cells.append(nbf.new_code_cell(
        "def show_figure(number):\n"
        "    filename, title = FIGURES[number - 1]\n"
        "    display(Markdown(f'**Figure {number}. {title}.**'))\n"
        "    display(Image(filename=str(run_dir / 'figures' / filename), width=880))\n"
        "show_figure(1)"))
    cells.append(nbf.new_markdown_cell(
        "## Error analysis\n\nThe tables and figures use all validation observations. Residuals use observed "
        "minus predicted dollars. Calibration bins use training predictions, while P90 and P99 use observed "
        "training payments. The resulting tail groups are retrospective diagnostics."))
    cells.append(nbf.new_code_cell(
        "paired, residuals, calibration, threshold, group = error_interpretation(run)\n"
        "show_figure(2)\nprint(paired)\nshow_figure(3)\nprint(residuals)"))
    cells.append(nbf.new_code_cell(
        "show_figure(4)\nprint(calibration)\n"
        "display(run.calibration.loc[run.calibration.candidate_id.eq(run.winner.candidate_id),"
        " ['bin','train_n','n','predicted_mean','observed_mean','bias']])"))
    cells.append(nbf.new_code_cell(
        "show_figure(5)\nprint(threshold)\ndisplay(tail_table(run))\n"
        "display(subgroup_table(run))\nprint(group)"))
    cells.append(nbf.new_markdown_cell(
        "## Frozen comparison\n\nThe fixed time split can differ in event mix across periods, and selection "
        "on two validation years can favor a candidate. Claim IDs cannot establish property independence, "
        "and historical predictor availability is uncertain. The course’s final comparison requires both "
        "frozen conventional comparators and the frozen neural model on the same 46,414 IDs. Reading this "
        "notebook leaves the held-out scoring path untouched."))
    cells.append(nbf.new_code_cell(
        "print('Named baseline:', run.freeze['named_baseline_candidate_id'])\n"
        "print('Selected conventional model:', run.freeze['overall_candidate_id'])\n"
        "print('Metric policy: equal-weight 2025-dollar RMSE, MAE, R², bias and aggregate ratio')\n"
        "display(Markdown('[Frozen comparison protocol](section_4_handoff.md)'))"))
    book = nbf.new_notebook(cells=cells, metadata={
        "kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python"},
    })
    client = NotebookClient(book, timeout=240, kernel_name="python3",
                            resources={"metadata":{"path":str(run.root)}}, allow_errors=False)
    client.execute(cwd=str(run.root))
    for c in book.cells:
        if c.cell_type == "code" and (c.execution_count is None or
                                      any(o.output_type == "error" for o in c.outputs)):
            raise ValueError("Incomplete report notebook execution")
    nbformat.validate(book)
    nbformat.write(book, run.root / "section_3_benchmark_model.ipynb")


def build_report(out, project_root):
    """Publish the paper and handoff from completed benchmarks and diagnostics."""
    out, project_root = Path(out).resolve(), Path(project_root).resolve()
    run = read_run(out)
    text = report_text(run, project_root).strip() + "\n"
    (out / "section_3_benchmark_model.md").write_text(text, encoding="utf-8")
    (out / "section_3_benchmark_model.html").write_text(render_html(text, out), encoding="utf-8")
    (out / "section_4_handoff.md").write_text(handoff_text(run, project_root), encoding="utf-8")
    _notebook(run, project_root)
