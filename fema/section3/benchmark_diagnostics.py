"""Validation error diagnostics for the frozen Section 3 model candidates."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from section3.benchmark_models import scores


FAMILY_LABELS = {
    "B0": "Training mean",
    "B1": "OLS with nonnegative projection",
    "B2": "Ridge",
    "B3": "Gamma GLM",
    "B4": "Histogram boosting",
}
FIGURES = [
    "01_model_comparison.png",
    "02_observed_predicted.png",
    "03_residuals.png",
    "04_calibration.png",
    "05_tail_error.png",
]
COLORS = {"ink": "#193449", "teal": "#087E80", "orange": "#C26935",
          "muted": "#53728C", "light": "#A9CBD7", "grid": "#DCE4E8"}


def calibration_edges(train_prediction):
    """Use observed training quantiles, preserving whole ties in one interval."""
    values = np.asarray(train_prediction, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Training calibration predictions must be a finite, nonempty vector")
    cuts = np.quantile(values, np.arange(1, 10) / 10.0, method="inverted_cdf")
    return np.r_[-np.inf, np.unique(cuts[cuts > values.min()]), np.inf]


def bin_numbers(values, edges):
    """One-based, left-closed bins; outer bins cover future finite predictions."""
    return 1 + np.searchsorted(edges[1:-1], np.asarray(values), side="right")


def checked_records(dev_split, prediction, split):
    """Reject a row-order error before joining metadata by verified claim ID."""
    expected_ids = np.asarray(dev_split["id"])
    expected_y = np.asarray(dev_split["y"])
    if not np.array_equal(prediction["id"].to_numpy(), expected_ids):
        raise ValueError(f"Prediction ID order differs from the {split} release")
    if not np.array_equal(prediction["observed"].to_numpy(), expected_y):
        raise ValueError(f"Prediction observations differ from the {split} target")
    if not prediction["split"].eq(split).all():
        raise ValueError(f"Wrong prediction split for {split}")
    raw = prediction["raw_prediction"].to_numpy()
    scored = prediction["prediction"].to_numpy()
    if not np.isfinite(raw).all() or not np.array_equal(scored, np.maximum(raw, 0)):
        raise ValueError("Predictions disagree with the finite nonnegative scoring policy")
    fields = ["id", "split", "loss_year", "occupancy_group", "countyCode"]
    meta = dev_split["meta"][fields]
    if (len(meta) != len(expected_ids) or not meta["split"].eq(split).all()
            or meta["id"].isna().any() or prediction["id"].isna().any()):
        raise ValueError(f"Invalid {split} metadata keys or row count")
    records = prediction.merge(meta, on=["id", "split"], how="left",
                               validate="one_to_one", indicator=True, sort=False)
    if (not records["_merge"].eq("both").all()
            or not np.array_equal(records["id"].to_numpy(), expected_ids)):
        raise ValueError(f"Metadata join did not preserve every {split} prediction")
    return records.drop(columns="_merge")


def diagnostic_scores(rows, total_sse):
    n = len(rows)
    if n:
        actual = rows["observed"].to_numpy()
        predicted = rows["prediction"].to_numpy()
        metrics = scores(actual, predicted)
        errors = actual - predicted
        sse = float(np.dot(errors, errors))
        under_fraction = float(np.mean(errors > 0))
    else:
        metrics = {name: None for name in ["rmse", "mae", "r2", "bias", "aggregate_ratio"]}
        metrics.update(n=0, observed_total=0.0, predicted_total=0.0,
                       undefined_reason="No validation records")
        sse = 0.0
        under_fraction = None
    metrics.update(sparse=(n < 30), sse=sse, sse_share=sse / total_sse if total_sse else None,
                   sse_share_undefined_reason="" if total_sse else "Total squared error is zero",
                   underprediction_fraction=under_fraction)
    return metrics


def subgroup_rows(records, total_sse):
    result = []
    for field in ["loss_year", "occupancy_group", "countyCode"]:
        labels = records[field].astype("string").str.strip().replace("", pd.NA)
        if field in {"loss_year", "countyCode"}:
            labels = labels.str.replace(r"^(\d+)\.0$", r"\1", regex=True)
        labels = labels.fillna("<missing>")
        field_rows = []
        for label, group in records.groupby(labels, sort=True):
            field_rows.append({"group_field": field, "group_value": str(label),
                               **diagnostic_scores(group, total_sse)})
        if sum(row["n"] for row in field_rows) != len(records):
            raise ValueError(f"Subgroup counts do not reconcile for {field}")
        result.extend(field_rows)
    return result


def tail_rows(records, total_sse, p90, p99):
    intervals = [
        ("cumulative", "at_or_above_p90", p90, np.inf),
        ("cumulative", "at_or_above_p99", p99, np.inf),
        ("exclusive", "below_p90", -np.inf, p90),
        ("exclusive", "p90_to_p99", p90, p99),
        ("exclusive", "at_or_above_p99", p99, np.inf),
    ]
    result = []
    for scope, band, lo, hi in intervals:
        observed = records["observed"]
        group = records.loc[(observed >= lo) & (observed < hi)]
        result.append({"scope": scope, "band": band, "lower_inclusive": lo,
                       "upper_exclusive": hi, **diagnostic_scores(group, total_sse)})
    exclusive = [r for r in result if r["scope"] == "exclusive"]
    if sum(r["n"] for r in exclusive) != len(records) or not np.isclose(
            sum(r["sse"] for r in exclusive), total_sse, rtol=1e-12):
        raise ValueError("Exclusive tail bands do not reconcile to the validation cohort")
    return result


def calibration_rows(train_prediction, records):
    edges = calibration_edges(train_prediction)
    train_bins = bin_numbers(train_prediction, edges)
    val_bins = bin_numbers(records["prediction"], edges)
    result = []
    for number, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        group = records.loc[val_bins == number]
        n = len(group)
        result.append({
            "bin": number, "lower_inclusive": lo, "upper_exclusive": hi,
            "train_n": int(np.count_nonzero(train_bins == number)), "n": n,
            "observed_mean": group["observed"].mean() if n else None,
            "predicted_mean": group["prediction"].mean() if n else None,
            "bias": (group["prediction"] - group["observed"]).mean() if n else None,
            "sparse": n < 30, "undefined_reason": "" if n else "No validation records",
        })
    if sum(r["n"] for r in result) != len(records) or any(r["train_n"] == 0 for r in result):
        raise ValueError("Training-derived calibration bin counts do not reconcile")
    return result


def dollars(value, _pos=None):
    magnitude = abs(value)
    if magnitude >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if magnitude >= 1_000:
        return f"{value / 1_000:g}k"
    return f"{value:g}"


def save_figure(fig, directory, index):
    fig.savefig(directory / FIGURES[index], dpi=175, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def style_axis(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(COLORS["grid"])
    ax.tick_params(length=0, pad=4, colors=COLORS["ink"])
    ax.grid(axis=grid, alpha=0.7, linewidth=0.6, color=COLORS["grid"])
    ax.set_axisbelow(True)


def comparison_plot(comparison, directory):
    work = comparison.sort_values("family")
    pos = np.arange(len(work))
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.3), sharey=True, layout="constrained")
    fig.suptitle("Dollar errors by conventional model", fontweight="bold")
    for ax, split in zip(axes, ["train", "validation"]):
        ax.set_title("Training" if split == "train" else "Validation", loc="left")
        for offset, metric, color in [(-0.17, "rmse", COLORS["ink"]), (0.17, "mae", COLORS["teal"])]:
            ax.barh(pos + offset, work[f"{split}_{metric}"], height=0.25,
                    color=color, label=metric.upper(), zorder=2)
        ax.set_yticks(pos, [FAMILY_LABELS[f] for f in work["family"]])
        for i, status in enumerate(work["status"]):
            if status != "eligible":
                ax.annotate("Unavailable", xy=(0, i), xytext=(4, 0), textcoords="offset points")
        ax.set_xlabel("Error (2025 USD)")
        ax.xaxis.set_major_formatter(FuncFormatter(dollars))
        style_axis(ax, grid="x")
    limits = max(ax.get_xlim()[1] for ax in axes)
    for ax in axes:
        ax.set_xlim(0, limits)
    axes[0].invert_yaxis()
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    save_figure(fig, directory, 0)


def display_coordinates(values):
    """Signed log1p display with a $1,000 scale; the metric calculations use dollars."""
    values = np.asarray(values, dtype=np.float64)
    return np.sign(values) * np.log1p(np.abs(values) / 1_000.0)


def display_ticks(low, high):
    limit = max(abs(low), abs(high), 1)
    largest = int(np.floor(np.log10(limit)))
    smallest = min(3, max(0, largest - 2))
    ticks = [10**power for power in range(smallest, largest + 1)]
    return [v for v in [-t for t in ticks[::-1]] + [0] + ticks if low <= v <= high]


def draw_payment_ticks(ax, low, high, axis):
    ticks = display_ticks(low, high)
    values = display_coordinates(ticks)
    labels = [dollars(t) for t in ticks]
    if axis == "x":
        ax.set_xticks(values, labels)
    else:
        ax.set_yticks(values, labels)


def paired_scatter(errors, comparison, directory, residual):
    eligible = comparison.loc[comparison["status"].eq("eligible")]
    chosen = eligible.loc[eligible["selected_overall"].astype(bool), "family"].item()
    families = list(dict.fromkeys(f for f in ["B1", chosen] if f in set(eligible["family"])))
    subset = errors.loc[errors["family"].isin(families)]
    xmax = float(subset["prediction"].max())
    if residual:
        ymin = min(0.0, float(subset["residual"].min()))
        ymax = max(0.0, float(subset["residual"].max()))
    else:
        xmax = max(xmax, float(subset["observed"].max()))
        ymin, ymax = 0, xmax
    fig, axes = plt.subplots(1, len(families), figsize=(5.1 * len(families) + .7, 4.9),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    title = "Validation residuals versus predicted payments" if residual else "Observed versus predicted validation payments"
    desc = ("Residual = observed − predicted. Positive values indicate underprediction."
            if residual else "The dashed line marks equality between observed and predicted payment.")
    description = desc + "\n" + "Axes use log1p(|dollars| / 1,000) and retain zero. Tick labels show 2025 USD."
    fig.suptitle(title + "\n" + description, fontsize=12)
    for ax, family in zip(axes[0], families):
        data = subset.loc[subset["family"].eq(family)]
        y = data["residual"] if residual else data["observed"]
        ax.scatter(display_coordinates(data["prediction"]), display_coordinates(y), s=7,
                   color=COLORS["teal"], alpha=0.18, linewidths=0, rasterized=True)
        ax.set_title(FAMILY_LABELS[family], loc="left", fontsize=10.5, fontweight="bold")
        if residual:
            ax.axhline(0, color=COLORS["orange"], linewidth=1.2, linestyle="--")
        else:
            end = float(display_coordinates(xmax))
            ax.plot([0, end], [0, end], color=COLORS["orange"], linestyle="--", linewidth=1.2)
        draw_payment_ticks(ax, 0, xmax, "x")
        draw_payment_ticks(ax, ymin, ymax, "y")
        ax.set_xlabel("Predicted payment (2025 USD)")
        style_axis(ax)
        ax.set_ylabel(("Residual" if residual else "Observed payment") + " (2025 USD)")
    save_figure(fig, directory, 2 if residual else 1)


def calibration_plot(bins, directory):
    families = sorted(bins["family"].unique())
    fig, axes = plt.subplots(len(families), 1, figsize=(9.2, 1.7 * len(families) + 1.0),
                             squeeze=False, sharey=True, layout="constrained")
    fig.suptitle("Validation calibration within training-defined prediction bins\n"
                 "Points show mean payments in 2025 USD. Counts in parentheses are validation records.",
                 fontsize=12)
    maximum_bins = int(bins["bin"].max())
    # Set the shared scale from every plotted mean before drawing the first model.
    maximum_payment = float(bins[["observed_mean", "predicted_mean"]].max().max())
    upper_payment = max(1.0, maximum_payment * 1.07)
    for ax, family in zip(axes[:, 0], families):
        rows = bins.loc[bins["family"].eq(family)]
        ax.plot(rows["bin"], rows["observed_mean"], marker="o", markersize=4,
                color=COLORS["teal"], label="Observed mean")
        ax.plot(rows["bin"], rows["predicted_mean"], marker="s", markersize=3,
                color=COLORS["orange"], linestyle="--", label="Predicted mean")
        ax.set_xticks(rows["bin"], [f"{b}\n({n:,})" for b, n in zip(rows["bin"], rows["n"])])
        ax.set_xlim(0.7, maximum_bins + .3)
        ax.set_ylim(0, upper_payment)
        ax.yaxis.set_major_formatter(FuncFormatter(dollars))
        ax.set_ylabel("2025 USD")
        ax.set_title(FAMILY_LABELS[family], loc="left", fontsize=10, fontweight="bold", pad=2)
        style_axis(ax)
    axes[0, 0].legend(loc="upper right", ncols=2, frameon=False, fontsize=8)
    axes[-1, 0].set_xlabel("Training prediction bin, low to high")
    save_figure(fig, directory, 3)


def tail_plot(tails, directory):
    bins = tails.loc[tails["scope"].eq("exclusive")]
    families = sorted(bins["family"].unique())
    fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
    fig.suptitle("Share of validation squared error by observed-payment band", fontweight="bold")
    ax.set_title("Bands use the training P90 and P99. Counts are shared across models.",
                 loc="left", fontsize=10)
    offsets = np.zeros(len(families))
    positions = np.arange(len(families))
    for band, label, color in [
        ("below_p90", "Below P90", COLORS["light"]),
        ("p90_to_p99", "P90 to below P99", COLORS["teal"]),
        ("at_or_above_p99", "P99 and above", COLORS["ink"]),
    ]:
        group = bins.loc[bins["band"].eq(band)].set_index("family").loc[families]
        widths = group["sse_share"].to_numpy(dtype=float) * 100
        ax.barh(positions, np.nan_to_num(widths, nan=0.0), left=offsets, color=color, height=.62,
                label=f"{label} (n={group['n'].iloc[0]:,})")
        for position, x, w in zip(positions, offsets, widths):
            if w >= 7:
                ax.text(x+w/2, position, f"{w:.1f}%", va="center", ha="center",
                        color=COLORS["ink"] if color == COLORS["light"] else "white", fontsize=9)
        offsets += np.nan_to_num(widths, nan=0.0)
    for position, share in zip(positions, offsets):
        if share == 0:
            ax.text(1, position, "Undefined (zero total squared error)", va="center")
    ax.set_yticks(np.arange(len(families)), [FAMILY_LABELS[f] for f in families])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of total squared error (%)")
    style_axis(ax, grid="x")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncols=3, frameon=False, fontsize=8)
    save_figure(fig, directory, 4)


def build_diagnostics(dev, spec, out):
    """Compute every diagnostic from all validation rows and training-only thresholds."""
    out = Path(out)
    results, figures = out / "results", out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    comparison = pd.read_csv(results / "family_comparison.csv")
    eligible = comparison.loc[comparison["status"].eq("eligible")]
    if eligible.empty or eligible["family"].duplicated().any() or eligible["selected_overall"].sum() != 1:
        raise ValueError("Expected one winner per eligible family and one overall winner")
    tables = {split: pd.read_parquet(out / "predictions" / f"{split}.parquet")
              for split in ("train", "validation")}
    expected_pairs = set(eligible[["family", "candidate_id"]].itertuples(index=False, name=None))
    for split, table in tables.items():
        pairs = set(table[["family", "candidate_id"]].itertuples(index=False, name=None))
        if pairs != expected_pairs:
            raise ValueError(f"Unexpected prediction candidates in {split}")
    p90, p99 = np.quantile(dev["train"]["y"], [.90, .99], method="linear")
    thresholds = {"training_n": len(dev["train"]["y"]), "p90": float(p90), "p99": float(p99),
                  "quantile_method": "linear", "unit": "2025 USD",
                  "lower_boundary": "inclusive", "upper_boundary": "exclusive"}
    (results / "tail_thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n")
    tails, subgroups, bins, errors = [], [], [], []
    for winner in eligible.itertuples(index=False):
        identity = {"family": winner.family, "candidate_id": winner.candidate_id}
        train = tables["train"].loc[tables["train"]["candidate_id"].eq(winner.candidate_id)]
        train = checked_records(dev["train"], train, "train")
        validation = tables["validation"].loc[tables["validation"]["candidate_id"].eq(winner.candidate_id)]
        validation = checked_records(dev["validation"], validation, "validation")
        validation["residual"] = validation["observed"] - validation["prediction"]
        validation["absolute_error"] = validation["residual"].abs()
        validation["squared_error"] = validation["residual"] ** 2
        sse = validation["squared_error"].sum()
        errors.append(validation)
        for target, rows in [
            (tails, tail_rows(validation, sse, p90, p99)),
            (subgroups, subgroup_rows(validation, sse)),
            (bins, calibration_rows(train["prediction"], validation)),
        ]:
            target.extend({**identity, **r} for r in rows)
    tails = pd.DataFrame(tails)
    bins = pd.DataFrame(bins)
    errors = pd.concat(errors, ignore_index=True)
    tails.to_csv(results / "tail_diagnostics.csv", index=False)
    pd.DataFrame(subgroups).to_csv(results / "validation_subgroups.csv", index=False)
    bins.to_csv(results / "calibration_bins.csv", index=False)
    errors.to_parquet(results / "validation_errors.parquet", index=False)
    with plt.rc_context({"axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.titlesize": 12, "font.size": 10, "font.family": "DejaVu Sans",
                         "figure.titlesize": 14, "axes.labelcolor": COLORS["ink"],
                         "axes.titlecolor": COLORS["ink"], "text.color": COLORS["ink"]}):
        comparison_plot(comparison, figures)
        paired_scatter(errors, comparison, figures, residual=False)
        paired_scatter(errors, comparison, figures, residual=True)
        calibration_plot(bins, figures)
        tail_plot(tails, figures)
    summary = {
        "validation_n": len(dev["validation"]["id"]), "all_validation_rows_used_for_plots": True,
        "tail_thresholds": thresholds, "calibration_bin_method": "inverse empirical training CDF; unique training deciles above the minimum, left-closed intervals, unbounded outer edges",
        "sparse_rule": "n < 30", "residual": "observed - projected prediction",
        "signed_bias": "projected prediction - observed, averaged within group",
        "figures": dict(zip(FIGURES, ["results/family_comparison.csv", "results/validation_errors.parquet",
                                      "results/validation_errors.parquet", "results/calibration_bins.csv",
                                      "results/tail_diagnostics.csv"])),
    }
    (results / "diagnostics_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
