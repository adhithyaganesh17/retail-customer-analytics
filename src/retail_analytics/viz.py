"""Static figures for the report (matplotlib, validated reference palette)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEGMENT_COLORS = {"Champions": SERIES[0], "Loyal": SERIES[2], "Promising": SERIES[5],
                  "Need Attention": SERIES[3], "At Risk": SERIES[1], "Hibernating": "#9c9c9c"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
})

GBP = mtick.FuncFormatter(lambda v, _: f"£{v/1e6:.1f}M" if abs(v) >= 1e6
                          else (f"£{v/1e3:.0f}K" if abs(v) >= 1e3 else f"£{v:.0f}"))


def _save(fig, path):
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def monthly_revenue(monthly: pd.Series, path):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = monthly.index.strftime("%b %y")
    ax.plot(x, monthly.values, color=SERIES[0], lw=2, marker="o", ms=5)
    ax.yaxis.set_major_formatter(GBP)
    ax.set_title("Monthly revenue (Dec 2011 is a partial month: 1–9 Dec)")
    ax.grid(axis="x", visible=False)
    i = int(np.argmax(monthly.values))
    ax.annotate(f"Peak {x[i]}: £{monthly.values[i]/1e6:.2f}M", (i, monthly.values[i]),
                xytext=(-120, -5), textcoords="offset points", color=TEXT, fontsize=9)
    _save(fig, path)


def hbar(series: pd.Series, title: str, path, fmt=GBP, color=SERIES[0], xlabel=None):
    s = series[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(s) + 1.2))
    ax.barh(s.index.astype(str), s.values, color=color, height=0.65)
    ax.xaxis.set_major_formatter(fmt)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    if xlabel:
        ax.set_xlabel(xlabel)
    _save(fig, path)


def segment_share(summary: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(8.5, 4))
    segs = summary.index.tolist()
    y = np.arange(len(segs))
    ax.barh(y + 0.18, summary["CustomerShare"], height=0.34, color="#b3b3b3", label="Share of customers")
    ax.barh(y - 0.18, summary["RevenueShare"], height=0.34,
            color=[SEGMENT_COLORS[s] for s in segs], label="Share of revenue")
    for i, s in enumerate(segs):
        ax.text(summary["RevenueShare"].iloc[i] + 0.005, i - 0.18,
                f"{summary['RevenueShare'].iloc[i]:.0%}", va="center", fontsize=9, color=TEXT)
        ax.text(summary["CustomerShare"].iloc[i] + 0.005, i + 0.18,
                f"{summary['CustomerShare'].iloc[i]:.0%}", va="center", fontsize=9, color=TEXT2)
    ax.set_yticks(y, segs)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_title("RFM segments: share of customers vs share of revenue")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def rfm_scatter(scored: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for seg, c in SEGMENT_COLORS.items():
        d = scored[scored["Segment"] == seg]
        ax.scatter(d["Recency"], d["Monetary"].clip(lower=1), s=10, alpha=0.55, color=c,
                   label=seg, edgecolors="none")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(GBP)
    ax.set_xlabel("Recency (days since last purchase)")
    ax.set_ylabel("Monetary (total spend, log scale)")
    ax.set_title("Customers by recency and spend, coloured by RFM segment")
    ax.legend(frameon=False, markerscale=2, ncol=3, loc="upper right", fontsize=8.5)
    _save(fig, path)


def cohort_heatmap(retention: pd.DataFrame, path):
    r = retention.copy()
    fig, ax = plt.subplots(figsize=(11, 5.8))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#ffffff"] + SEQ)
    data = r.iloc[:, 1:].values.astype(float)
    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=np.nanmax(data), aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.3 else TEXT)
    ax.set_xticks(range(data.shape[1]), r.columns[1:])
    ax.set_yticks(range(len(r)), [f"{c}" for c in r.index])
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("Acquisition cohort")
    ax.set_title("Cohort retention: % of each cohort purchasing again N months later (Dec 2010 – Nov 2011)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, format=mtick.PercentFormatter(1.0, decimals=0), shrink=0.8)
    _save(fig, path)


def concentration_curve(monetary: pd.Series, path):
    s = monetary.sort_values(ascending=False).clip(lower=0)
    cum = s.cumsum() / s.sum()
    x = np.arange(1, len(s) + 1) / len(s)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(x, cum.values, color=SERIES[0], lw=2)
    ax.plot([0, 1], [0, 1], color="#b3b3b3", lw=1, ls="--")
    for f in (0.1, 0.2):
        yv = cum.values[int(len(s) * f) - 1]
        ax.scatter([f], [yv], color=SERIES[0], s=36, zorder=3)
        ax.annotate(f"Top {f:.0%} → {yv:.0%} of revenue", (f, yv), xytext=(10, -14),
                    textcoords="offset points", fontsize=9, color=TEXT)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Customers, ranked by revenue")
    ax.set_ylabel("Cumulative share of revenue")
    ax.set_title("Revenue concentration")
    _save(fig, path)


def clv_by_segment(df: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    segs = df.index.tolist()
    ax.bar(segs, df["AvgCLV_Pred"], color=[SEGMENT_COLORS[s] for s in segs], width=0.6)
    for i, v in enumerate(df["AvgCLV_Pred"]):
        ax.text(i, v, f"£{v:,.0f}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.yaxis.set_major_formatter(GBP)
    ax.set_title("Predicted 12-month CLV per customer, by segment (BG/NBD × Gamma-Gamma)")
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def churn_importance(imp: pd.DataFrame, path):
    d = imp.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh(d["feature"], d["importance"], xerr=d["std"], color=SERIES[0], height=0.6,
            error_kw={"ecolor": TEXT2, "lw": 1})
    ax.set_xlabel("Drop in test AUC when the feature is shuffled")
    ax.set_title("Churn model: permutation importance")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def forecast_plot(weekly: pd.Series, bt: dict, fwd: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(weekly.index, weekly.values, color=TEXT2, lw=1.6, label="Actual weekly revenue")
    best = bt["best_model"]
    ax.plot(bt["forecasts"].index, bt["forecasts"][best], color=SERIES[1], lw=2, ls="--",
            label=f"Back-test: {best}")
    if fwd is not None:
        ax.plot(fwd.index, fwd["Forecast"], color=SERIES[0], lw=2, label="Forward forecast")
    ax.axvline(bt["test"].index[0], color="#b3b3b3", lw=1)
    ax.yaxis.set_major_formatter(GBP)
    ax.set_title("Weekly revenue: 12-week hold-out back-test (Q4 peak not learnable from one year)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _save(fig, path)


def price_bands(bands: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].bar(bands.index.astype(str), bands["MedianQtyPerLine"], color=SERIES[0], width=0.6)
    axes[0].set_title("Median units per order line, by unit price")
    axes[1].bar(bands.index.astype(str), bands["RevenueShare"], color=SERIES[2], width=0.6)
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    axes[1].set_title("Share of revenue, by unit price")
    for a in axes:
        a.grid(axis="x", visible=False)
        a.tick_params(axis="x", labelsize=8.5)
    _save(fig, path)
