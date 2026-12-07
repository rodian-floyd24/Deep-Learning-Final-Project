"""Draw annual RMSE directly from the frozen-model scores."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import pandas as pd

HERE = Path(__file__).resolve().parent
rows = pd.read_csv(HERE / "scores.csv")
year = rows.loc[(rows.event == "All") & (rows.weight == "claim")
                & rows.period.isin(["2021", "2022", "2023", "2024"])
                & (rows.cohort != "Any valid claim opening")].copy()
counts = year.drop_duplicates("period").set_index("period").n
wide = year.pivot(index="period", columns="model", values="rmse").loc[counts.index]
assert len(counts) == 4 and counts["2024"] == 64826 and counts["2022"] == 37586
fig, ax = plt.subplots(figsize=(10, 5.2), dpi=180)
fig.subplots_adjust(left=0.105, right=0.96, top=0.76, bottom=0.24)
fig.text(0.105, 0.925, "The lowest RMSE depended on the loss year",
         fontsize=21, fontweight="bold", color="#172129")
fig.text(0.105, 0.865, "The same frozen OLS, Gamma and neural network were scored on each cohort.",
         fontsize=11.5, color="#47545e")
ax.axvspan(2.55, 3.42, color="#eef4f8", zorder=0)
ax.axvline(2.55, color="#bccbd3", linewidth=0.95)
for name, legend, color, marker, offset in (
        ("OLS", "Linear regression", "#125d90", "o", -.075),
        ("Gamma", "Gamma GLM", "#b05329", "s", 0),
        ("MLP", "Neural network", "#455665", "D", .075)):
    series = wide[name].to_numpy()
    ax.plot([0+offset, 1+offset, 2+offset], series[:3], color=color, marker=marker,
            markersize=5.7, linewidth=1.5, markeredgecolor="white", markeredgewidth=.6, label=legend)
    ax.plot([3+offset], series[3:], color=color, marker=marker, markersize=6.5,
            markeredgecolor="white", markeredgewidth=.7)
ax.set_xticks(range(4), [f"{y}\n{n:,} claims" for y, n in counts.items()])
ax.set_ylabel("RMSE in 2025 dollars", labelpad=10, color="#172129")
ax.yaxis.set_major_formatter(FuncFormatter(lambda amount, _: f"${amount/1000:,.0f}k"))
ax.yaxis.set_major_locator(MultipleLocator(50_000))
ax.set_xlim(-.3, 3.42)
ax.set_ylim(0, 310_000)
ax.set_axisbelow(True)
ax.grid(axis="y", color="#dce4e7", linewidth=.7)
ax.spines[["top","right","left"]].set_visible(False)
ax.spines["bottom"].set_color("#bccbd3")
ax.tick_params(axis="both", colors="#47545e", length=0, pad=8)
ax.legend(loc="upper left", bbox_to_anchor=(0, -.23), ncol=3, frameon=False,
          borderaxespad=0, columnspacing=1.6)
ax.text(-.26, 321000, "Original test, split by year", fontsize=10, color="#47545e")
ax.text(2.98, 321000, "2024 holdout", fontsize=10, color="#125d90", ha="center", weight="bold")
fig.text(.105, .045, "The 2024 claims had at least 24 months from opening to the November 2026 snapshot.",
         fontsize=9.6, color="#47545e")
fig.savefig(HERE / "rmse_by_loss_year.png", facecolor="white")
