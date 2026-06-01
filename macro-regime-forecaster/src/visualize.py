"""
visualize.py
------------
All charts for the project.
Saves publication-quality figures to ../results/
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec

REGIME_COLORS = {
    "Bull":    "#2ECC71",
    "Bear":    "#E67E22",
    "Crisis":  "#E74C3C",
    "Unknown": "#95A5A6",
}

plt.rcParams.update({
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "font.family":       "DejaVu Sans",
    "axes.titleweight":  "bold",
    "axes.titlesize":    13,
})


def plot_regimes(prices: pd.DataFrame, regimes: pd.Series, save_path: str = "../results/regimes.png") -> None:
    """SPY price with regime background shading."""
    fig, ax = plt.subplots(figsize=(14, 5))

    spy = prices["SPY"].loc[regimes.index].dropna()
    ax.plot(spy.index, spy.values, color="#2C3E50", lw=1.4, zorder=3, label="SPY")

    # Shade background by regime
    prev_regime = None
    start = None
    for date, regime in regimes.items():
        if regime != prev_regime:
            if prev_regime is not None and start is not None:
                ax.axvspan(start, date, alpha=0.20, color=REGIME_COLORS.get(prev_regime, "#aaa"), zorder=1)
            start = date
            prev_regime = regime
    if start:
        ax.axvspan(start, regimes.index[-1], alpha=0.20, color=REGIME_COLORS.get(prev_regime, "#aaa"), zorder=1)

    patches = [mpatches.Patch(color=REGIME_COLORS[r], alpha=0.5, label=r) for r in REGIME_COLORS if r != "Unknown"]
    ax.legend(handles=patches + [plt.Line2D([0],[0], color="#2C3E50", lw=1.5, label="SPY")],
              loc="upper left", framealpha=0.8)

    ax.set_title("Macro Regime Detection — S&P 500 with HMM Regime Shading")
    ax.set_ylabel("Price (USD)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_regime_distribution(regimes: pd.Series, save_path: str = "../results/regime_distribution.png") -> None:
    """Pie chart of time spent in each regime."""
    counts = regimes.value_counts()
    colors = [REGIME_COLORS.get(r, "#aaa") for r in counts.index]

    fig, ax = plt.subplots(figsize=(6, 5))
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.75,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    for t in autotexts:
        t.set_fontsize(11)
        t.set_fontweight("bold")
        t.set_color("white")
    ax.set_title("Time Spent in Each Macro Regime (2005–2024)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_cumulative_returns(results: pd.DataFrame, save_path: str = "../results/cumulative_returns.png") -> None:
    """Cumulative return of strategy vs benchmark."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1]})

    cum_strat = (1 + results["strategy"]).cumprod()
    cum_bench = (1 + results["benchmark"]).cumprod()

    ax = axes[0]
    ax.plot(cum_strat.index, cum_strat.values, color="#1B3A6B", lw=2.0, label="Regime Strategy")
    ax.plot(cum_bench.index, cum_bench.values, color="#95A5A6", lw=1.4, linestyle="--", label="Benchmark (SPY)")

    # Shade by regime
    for regime, color in REGIME_COLORS.items():
        mask = results["regime"] == regime
        if mask.any():
            dates = results.index[mask]
            for i in range(len(dates)):
                ax.axvspan(dates[i], dates[min(i+1, len(dates)-1)], alpha=0.06, color=color)

    ax.set_ylabel("Cumulative Return (base=1)")
    ax.set_title("Regime-Driven Dynamic Allocation vs. S&P 500")
    ax.legend(loc="upper left")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}x"))

    # Drawdown
    ax2 = axes[1]
    dd_strat = (cum_strat / cum_strat.cummax() - 1) * 100
    dd_bench = (cum_bench / cum_bench.cummax() - 1) * 100
    ax2.fill_between(dd_strat.index, dd_strat, 0, color="#1B3A6B", alpha=0.4, label="Strategy DD")
    ax2.plot(dd_bench.index, dd_bench, color="#95A5A6", lw=1, linestyle="--", label="Benchmark DD")
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend(loc="lower left", fontsize=9)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_regime_returns_heatmap(results: pd.DataFrame, save_path: str = "../results/regime_returns.png") -> None:
    """Average annualised return per asset per regime."""
    fig, ax = plt.subplots(figsize=(8, 4))

    regime_ret = results.groupby("regime")["strategy"].apply(
        lambda x: (1 + x).prod() ** (252 / len(x)) - 1
    ).sort_values() * 100

    colors = [REGIME_COLORS.get(r, "#aaa") for r in regime_ret.index]
    bars = ax.barh(regime_ret.index, regime_ret.values, color=colors, height=0.5, edgecolor="white")

    for bar, val in zip(bars, regime_ret.values):
        ax.text(val + (0.3 if val >= 0 else -0.3), bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", ha="left" if val >= 0 else "right", fontweight="bold")

    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Ann. Strategy Return (%)")
    ax.set_title("Annualised Strategy Return by Regime")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")
