"""
run.py
------
End-to-end pipeline:
  1. Download data
  2. Engineer features
  3. Train HMM regime model
  4. Run dynamic allocation backtest
  5. Print metrics & save charts

Usage:
    python run.py
    python run.py --start 2010-01-01 --end 2024-01-01
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader   import download_prices, download_macro, build_features
from src.regime_model  import train_and_evaluate
from src.allocation    import compute_portfolio_returns, print_comparison
from src.visualize     import (
    plot_regimes,
    plot_regime_distribution,
    plot_cumulative_returns,
    plot_regime_returns_heatmap,
)


def main(start: str = "2005-01-01", end: str | None = None) -> None:
    os.makedirs("results", exist_ok=True)

    print("=" * 55)
    print("  Macro Regime Forecaster — Full Pipeline")
    print("=" * 55)

    # 1. Data
    print("\n[1/4] Downloading market & macro data...")
    prices  = download_prices(start=start, end=end)
    macro   = download_macro(start=start,  end=end)
    features = build_features(prices, macro)
    print(f"      Features: {features.shape[1]} columns, {len(features)} days")

    # 2. Train HMM
    print("\n[2/4] Training Hidden Markov Model...")
    model, regimes, proba = train_and_evaluate(features)
    print(f"\n      Regime counts:\n{regimes.value_counts().to_string()}")

    # 3. Backtest
    print("\n[3/4] Running dynamic allocation backtest...")
    results = compute_portfolio_returns(prices, regimes)
    print_comparison(results)

    # 4. Charts
    print("\n[4/4] Generating charts → results/")
    plot_regimes(prices, regimes)
    plot_regime_distribution(regimes)
    plot_cumulative_returns(results)
    plot_regime_returns_heatmap(results)

    print("\nDone! Check the results/ folder for charts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2005-01-01")
    parser.add_argument("--end",   default=None)
    args = parser.parse_args()
    main(start=args.start, end=args.end)
