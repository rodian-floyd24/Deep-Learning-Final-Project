"""Plot flood versus permanent-water ROC curves on the prior diagnostic cohort."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from diagnose import ARMS, DATA, HERE, MULTICLASS, RESULTS, check, read


def roc(scores, is_flood):
    order = np.argsort(-scores, kind="stable")
    values, truth = scores[order], is_flood[order]
    distinct_ends = np.flatnonzero(np.r_[values[1:] != values[:-1], True])
    tp = np.cumsum(truth, dtype=np.int64)[distinct_ends]
    fp = distinct_ends + 1 - tp
    return np.r_[0, fp / (~truth).sum()], np.r_[0, tp / truth.sum()]


def main():
    results = read(RESULTS / "summary.json")
    issue = read(RESULTS / "issue.json")
    check(RESULTS / "issue.json", results["issue_sha256"])
    check(RESULTS / "forecasts.npz", issue["forecast_sha256"])
    check(DATA / "labels.npz", results["labels_sha256"])
    check(MULTICLASS / "primary_cohort.json", results["primary_cohort"]["selection_sha256"])
    metrics = read(HERE / "diagnosis.json")
    if metrics["receipts"]["prior_prediction_issue_sha256"] != results["issue_sha256"]:
        raise ValueError("The diagnosis receipt refers to a different prediction issue.")

    fig, ax = plt.subplots(figsize=(8.2, 5.5), layout=None)
    fig.subplots_adjust(top=0.78, bottom=0.18, left=0.13, right=0.96)
    fig.text(0.13, 0.92, "Flood scores separated water types less well", fontsize=17.5,
             weight="bold", color="#18323E")
    fig.text(0.13, 0.865, "Previously scored GEOID-Flood sample, pooled over 8 activations",
             fontsize=10.5, color="#475D65")
    styles = (("Binary CNN", "#246493"), ("Three-class CNN", "#BC562E"))
    with np.load(RESULTS / "forecasts.npz", allow_pickle=False) as forecast, np.load(DATA / "labels.npz", allow_pickle=False) as labels:
        if (not np.array_equal(forecast["tile_id"], labels["tile_id"])
                or not np.array_equal(forecast["event"], labels["event"])):
            raise ValueError("Reference and prediction grids differ.")
        y = labels["y"]
        cohort = np.isin(forecast["event"], results["primary_cohort"]["events"])
        use = (cohort[:, None, None]) & ((y == 1) | (y == 2))
        truth = y[use] == 2
        for arm, (name, color) in zip(ARMS, styles, strict=True):
            scores = forecast[arm][use]
            x, z = roc(scores, truth)
            auc = metrics["external_score_diagnostics"][arm]["pooled_auc"]["flood_vs_permanent_water"]
            ax.plot(x, z, color=color, linewidth=2.3, label=f"{name}  ·  AUC {auc:.3f}", zorder=3)
            mark = scores >= np.float32(issue["thresholds"][arm])
            ax.scatter(np.mean(mark[~truth]), np.mean(mark[truth]), color=color, edgecolors="white",
                       linewidths=0.9, s=65, zorder=5)

    ax.plot((0, 1), (0, 1), color="#87969B", linewidth=1, linestyle="--", zorder=2)
    ax.set(xlim=(0, 1), ylim=(0, 1.025), xlabel="Permanent-water cells flagged as flood",
           ylabel="Flood cells detected")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(xmax=1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#DEE6E7", linewidth=0.8)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color="#475D65", marker="o", linestyle="none"))
    labels.append("Frozen validation cutoff")
    ax.legend(handles, labels, loc="lower right", frameon=True, framealpha=0.95)
    fig.text(0.13, 0.045, f"{truth.sum():,} new-flood cells and {(~truth).sum():,} permanent-water cells. "
             "This is the prior diagnostic cohort.", fontsize=9, color="#475D65")
    output = HERE / "flood_vs_permanent_water.png"
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
