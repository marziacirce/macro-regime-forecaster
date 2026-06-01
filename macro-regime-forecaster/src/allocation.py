"""
allocation.py
-------------
Dynamic portfolio allocation driven by detected macro regime.

Strategy:
  - Bull   → equity-heavy (60% SPY, 20% EEM, 10% GLD, 10% TLT)
  - Bear   → defensive (20% SPY, 10% EEM, 30% GLD, 40% TLT)
  - Crisis → capital preservation (5% SPY,  0% EEM, 40% GLD, 55% TLT)

Rebalances daily based on the HMM's most probable regime.
"""

import numpy as np
import pandas as pd
from typing import Literal


REGIME_WEIGHTS: dict[str, dict[str, float]] = {
    "Bull": {
        "SPY": 0.60,
        "EEM": 0.20,
        "GLD": 0.10,
        "TLT": 0.10,
    },
    "Bear": {
        "SPY": 0.20,
        "EEM": 0.10,
        "GLD": 0.30,
        "TLT": 0.40,
    },
    "Crisis": {
        "SPY": 0.05,
        "EEM": 0.00,
        "GLD": 0.40,
        "TLT": 0.55,
    },
}

BENCHMARK_WEIGHTS = {"SPY": 1.0}  # 100% S&P 500


def compute_portfolio_returns(
    prices: pd.DataFrame,
    regimes: pd.Series,
    transaction_cost_bps: float = 5.0,
) -> pd.DataFrame:
    """
    Compute daily returns for the regime-driven portfolio and benchmark.

    Parameters
    ----------
    prices : DataFrame with columns SPY, EEM, GLD, TLT
    regimes : Series of regime labels aligned with prices index
    transaction_cost_bps : basis points charged on weight changes

    Returns
    -------
    DataFrame with columns: strategy, benchmark, regime
    """
    assets = ["SPY", "EEM", "GLD", "TLT"]
    px = prices[assets].copy().dropna()

    # Align regimes to price index
    common = px.index.intersection(regimes.index)
    px      = px.loc[common]
    reg     = regimes.loc[common]

    daily_returns = px.pct_change().dropna()
    reg = reg.loc[daily_returns.index]

    weights = pd.DataFrame(
        [REGIME_WEIGHTS.get(r, REGIME_WEIGHTS["Bear"]) for r in reg],
        index=reg.index,
        columns=assets,
    )

    # Transaction costs: penalise weight changes
    weight_changes = weights.diff().abs().sum(axis=1)
    tc = weight_changes * (transaction_cost_bps / 10_000)

    strategy_ret = (weights.shift(1) * daily_returns).sum(axis=1) - tc
    benchmark_ret = daily_returns["SPY"]

    result = pd.DataFrame({
        "strategy":  strategy_ret,
        "benchmark": benchmark_ret,
        "regime":    reg,
    }).dropna()

    return result


def compute_metrics(returns: pd.Series, freq: int = 252) -> dict:
    """Compute annualised performance metrics."""
    r = returns.dropna()
    ann_return  = (1 + r).prod() ** (freq / len(r)) - 1
    ann_vol     = r.std() * np.sqrt(freq)
    sharpe      = ann_return / ann_vol if ann_vol > 0 else 0.0
    cum         = (1 + r).cumprod()
    drawdown    = (cum / cum.cummax() - 1)
    max_dd      = drawdown.min()
    calmar      = ann_return / abs(max_dd) if max_dd != 0 else 0.0

    return {
        "Ann. Return":   f"{ann_return*100:.2f}%",
        "Ann. Volatility": f"{ann_vol*100:.2f}%",
        "Sharpe Ratio":  f"{sharpe:.2f}",
        "Max Drawdown":  f"{max_dd*100:.2f}%",
        "Calmar Ratio":  f"{calmar:.2f}",
    }


def print_comparison(results: pd.DataFrame) -> None:
    """Print side-by-side strategy vs benchmark metrics."""
    strat  = compute_metrics(results["strategy"])
    bench  = compute_metrics(results["benchmark"])

    print(f"\n{'Metric':<22} {'Strategy':>12} {'Benchmark (SPY)':>16}")
    print("-" * 52)
    for k in strat:
        print(f"{k:<22} {strat[k]:>12} {bench[k]:>16}")
