"""
generate_demo_charts.py
-----------------------
Generates demo charts using realistic synthetic market data.
Used for README visuals. Real data flows via run.py with yfinance.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
import os, sys, warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))
from src.allocation import compute_metrics

os.makedirs("results", exist_ok=True)

np.random.seed(42)

REGIME_COLORS = {"Bull": "#2ECC71", "Bear": "#E67E22", "Crisis": "#E74C3C"}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans", "axes.titleweight": "bold", "axes.titlesize": 13,
})

# ── 1. Simulate realistic market regimes (2005-2024) ────────────────────────
dates = pd.date_range("2005-01-03", "2024-12-31", freq="B")
N = len(dates)

# Known crisis periods (approximate)
crisis_periods = [
    ("2007-10-01", "2009-03-31"),  # GFC
    ("2011-07-01", "2011-10-31"),  # Euro debt crisis
    ("2020-02-01", "2020-06-30"),  # COVID
    ("2022-01-01", "2022-12-31"),  # Rate hike bear
]
bear_periods = [
    ("2015-07-01", "2016-02-29"),
    ("2018-10-01", "2019-01-31"),
]

true_regime = pd.Series("Bull", index=dates)
for s, e in bear_periods:
    true_regime.loc[s:e] = "Bear"
for s, e in crisis_periods:
    true_regime.loc[s:e] = "Crisis"

# Simulate SPY price path with regime-dependent drift/vol
spy_ret = pd.Series(index=dates, dtype=float)
for d in dates:
    r = true_regime[d]
    if r == "Bull":
        spy_ret[d] = np.random.normal(0.0006, 0.008)
    elif r == "Bear":
        spy_ret[d] = np.random.normal(-0.0002, 0.014)
    else:
        spy_ret[d] = np.random.normal(-0.0012, 0.025)

spy_price = 100 * (1 + spy_ret).cumprod()

# Simulate other assets
tlt_ret = pd.Series(index=dates, dtype=float)
gld_ret = pd.Series(index=dates, dtype=float)
eem_ret = pd.Series(index=dates, dtype=float)
vix     = pd.Series(index=dates, dtype=float)

for d in dates:
    r = true_regime[d]
    if r == "Bull":
        tlt_ret[d] = np.random.normal(0.0001, 0.006); gld_ret[d] = np.random.normal(0.0003, 0.009)
        eem_ret[d] = np.random.normal(0.0007, 0.012); vix[d]     = max(10, np.random.normal(15, 4))
    elif r == "Bear":
        tlt_ret[d] = np.random.normal(0.0004, 0.007); gld_ret[d] = np.random.normal(0.0005, 0.010)
        eem_ret[d] = np.random.normal(-0.0003, 0.015); vix[d]    = max(15, np.random.normal(25, 6))
    else:
        tlt_ret[d] = np.random.normal(0.0008, 0.010); gld_ret[d] = np.random.normal(0.0009, 0.014)
        eem_ret[d] = np.random.normal(-0.0018, 0.030); vix[d]    = max(25, np.random.normal(42, 10))

prices_df = pd.DataFrame({
    "SPY": spy_price,
    "TLT": 100 * (1 + tlt_ret).cumprod(),
    "GLD": 100 * (1 + gld_ret).cumprod(),
    "EEM": 100 * (1 + eem_ret).cumprod(),
    "VIX": vix,
}, index=dates)

# ── 2. Build features and fit HMM ───────────────────────────────────────────
feat = pd.DataFrame(index=dates)
feat["spy_ret_1m"]   = spy_ret.rolling(21).mean()
feat["spy_vol_1m"]   = spy_ret.rolling(21).std() * np.sqrt(252)
feat["vix_level"]    = vix
feat["vix_chg_1m"]   = vix.pct_change(21)
feat["yield_spread"] = np.random.normal(1.5, 1.0, N)  # synthetic spread
feat.dropna(inplace=True)

scaler = StandardScaler()
X = scaler.fit_transform(feat.values)

hmm = GaussianHMM(n_components=3, covariance_type="full", n_iter=300, random_state=42)
hmm.fit(X)
states = hmm.predict(X)

# Label by VIX mean
state_vix = {s: feat["vix_level"].values[states == s].mean() for s in range(3)}
by_vix = sorted(state_vix, key=state_vix.get, reverse=True)
state_labels = {by_vix[0]: "Crisis"}
rest = by_vix[1:]
bull = max(rest, key=lambda s: feat["spy_ret_1m"].values[states == s].mean())
bear = min(rest, key=lambda s: feat["spy_ret_1m"].values[states == s].mean())
state_labels[bull] = "Bull"
state_labels[bear] = "Bear"

regimes = pd.Series([state_labels[s] for s in states], index=feat.index, name="regime")

# ── 3. Portfolio backtest ────────────────────────────────────────────────────
WEIGHTS = {
    "Bull":   {"SPY": 0.60, "EEM": 0.20, "GLD": 0.10, "TLT": 0.10},
    "Bear":   {"SPY": 0.20, "EEM": 0.10, "GLD": 0.30, "TLT": 0.40},
    "Crisis": {"SPY": 0.05, "EEM": 0.00, "GLD": 0.40, "TLT": 0.55},
}
assets = ["SPY", "EEM", "GLD", "TLT"]
px = prices_df[assets].loc[regimes.index]
daily_ret = px.pct_change().dropna()
reg_aligned = regimes.loc[daily_ret.index]
weights = pd.DataFrame([WEIGHTS[r] for r in reg_aligned], index=reg_aligned.index, columns=assets)
tc = weights.diff().abs().sum(axis=1) * 0.0005
strategy_ret = (weights.shift(1) * daily_ret).sum(axis=1) - tc
benchmark_ret = daily_ret["SPY"]

results = pd.DataFrame({"strategy": strategy_ret, "benchmark": benchmark_ret, "regime": reg_aligned}).dropna()

# ── CHART 1: SPY + regime shading ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(prices_df["SPY"].loc[regimes.index], color="#2C3E50", lw=1.4, zorder=3, label="SPY")
prev, start = None, None
for date, regime in regimes.items():
    if regime != prev:
        if prev and start:
            ax.axvspan(start, date, alpha=0.22, color=REGIME_COLORS[prev], zorder=1)
        start, prev = date, regime
ax.axvspan(start, regimes.index[-1], alpha=0.22, color=REGIME_COLORS[prev], zorder=1)
patches = [mpatches.Patch(color=c, alpha=0.6, label=r) for r, c in REGIME_COLORS.items()]
ax.legend(handles=patches + [plt.Line2D([0],[0], color="#2C3E50", lw=1.5, label="SPY")], loc="upper left")
ax.set_title("Macro Regime Detection — S&P 500 with HMM Regime Shading (2005–2024)")
ax.set_ylabel("Price (USD, base=100)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout(); fig.savefig("results/regimes.png", dpi=150, bbox_inches="tight"); plt.close()
print("Saved results/regimes.png")

# ── CHART 2: Pie chart ───────────────────────────────────────────────────────
counts = regimes.value_counts()
colors = [REGIME_COLORS[r] for r in counts.index]
fig, ax = plt.subplots(figsize=(5, 5))
_, _, autotexts = ax.pie(counts.values, labels=counts.index, colors=colors, autopct="%1.1f%%",
    startangle=140, pctdistance=0.75, wedgeprops={"edgecolor": "white", "linewidth": 2})
for t in autotexts:
    t.set_fontsize(11); t.set_fontweight("bold"); t.set_color("white")
ax.set_title("Time in Each Regime (2005–2024)")
fig.tight_layout(); fig.savefig("results/regime_distribution.png", dpi=150, bbox_inches="tight"); plt.close()
print("Saved results/regime_distribution.png")

# ── CHART 3: Cumulative returns + drawdown ───────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1]})
cum_s = (1 + results["strategy"]).cumprod()
cum_b = (1 + results["benchmark"]).cumprod()
ax = axes[0]
ax.plot(cum_s, color="#1B3A6B", lw=2.2, label="Regime Strategy")
ax.plot(cum_b, color="#95A5A6", lw=1.5, ls="--", label="Benchmark (SPY)")
for regime, color in REGIME_COLORS.items():
    idx = results.index[results["regime"] == regime]
    for i in range(len(idx) - 1):
        ax.axvspan(idx[i], idx[i+1], alpha=0.05, color=color)
ax.set_ylabel("Cumulative Return"); ax.set_title("Regime-Driven Dynamic Allocation vs. S&P 500")
ax.legend(); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}x"))
ax2 = axes[1]
dd_s = (cum_s / cum_s.cummax() - 1) * 100
dd_b = (cum_b / cum_b.cummax() - 1) * 100
ax2.fill_between(dd_s.index, dd_s, 0, color="#1B3A6B", alpha=0.4, label="Strategy")
ax2.plot(dd_b, color="#95A5A6", lw=1, ls="--", label="Benchmark")
ax2.set_ylabel("Drawdown (%)"); ax2.legend(fontsize=9)
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout(); fig.savefig("results/cumulative_returns.png", dpi=150, bbox_inches="tight"); plt.close()
print("Saved results/cumulative_returns.png")

# ── CHART 4: Return by regime ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 3.5))
regime_ret = results.groupby("regime")["strategy"].apply(
    lambda x: ((1+x).prod()**(252/len(x))-1)*100).sort_values()
colors2 = [REGIME_COLORS[r] for r in regime_ret.index]
bars = ax.barh(regime_ret.index, regime_ret.values, color=colors2, height=0.45, edgecolor="white")
for bar, val in zip(bars, regime_ret.values):
    ax.text(val + (0.4 if val >= 0 else -0.4), bar.get_y() + bar.get_height()/2,
            f"{val:.1f}%", va="center", ha="left" if val >= 0 else "right", fontweight="bold")
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Ann. Strategy Return (%)"); ax.set_title("Strategy Return by Macro Regime")
fig.tight_layout(); fig.savefig("results/regime_returns.png", dpi=150, bbox_inches="tight"); plt.close()
print("Saved results/regime_returns.png")

# ── Print metrics ─────────────────────────────────────────────────────────────
def metrics(r):
    ann = (1+r).prod()**(252/len(r))-1
    vol = r.std()*np.sqrt(252)
    dd  = ((1+r).cumprod()/((1+r).cumprod()).cummax()-1).min()
    return {"Ann. Return": f"{ann*100:.2f}%", "Ann. Vol": f"{vol*100:.2f}%",
            "Sharpe": f"{ann/vol:.2f}", "Max Drawdown": f"{dd*100:.2f}%"}

s = metrics(results["strategy"]); b = metrics(results["benchmark"])
print(f"\n{'Metric':<20} {'Strategy':>12} {'Benchmark':>12}")
print("-"*46)
for k in s: print(f"{k:<20} {s[k]:>12} {b[k]:>12}")
