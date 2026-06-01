"""
data_loader.py
--------------
Downloads macro indicators (FRED) and market data (Yahoo Finance).
No API key required for Yahoo. FRED key optional (falls back to yfinance proxies).
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime


# ── Market tickers ──────────────────────────────────────────────────────────
TICKERS = {
    "SPY":  "S&P 500 ETF",
    "TLT":  "20Y Treasury ETF",
    "GLD":  "Gold ETF",
    "EEM":  "Emerging Markets ETF",
    "VIX":  "^VIX",          # volatility index
}

# ── Macro features via Yahoo proxies ────────────────────────────────────────
MACRO_TICKERS = {
    "^TNX":  "10Y_yield",    # 10-year Treasury yield
    "^IRX":  "3M_yield",     # 3-month T-bill
    "DX-Y.NYB": "DXY",       # Dollar Index
    "GC=F":  "Gold_futures",
    "CL=F":  "Oil_futures",
}


def download_prices(start: str = "2005-01-01", end: str | None = None) -> pd.DataFrame:
    """Download adjusted close prices for main asset tickers."""
    end = end or datetime.today().strftime("%Y-%m-%d")
    tickers = list(TICKERS.keys())
    tickers.remove("VIX")
    tickers.append("^VIX")

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"].copy()
    prices.columns = [c.replace("^", "") for c in prices.columns]
    prices.dropna(how="all", inplace=True)
    return prices


def download_macro(start: str = "2005-01-01", end: str | None = None) -> pd.DataFrame:
    """Download macro proxy series from Yahoo Finance."""
    end = end or datetime.today().strftime("%Y-%m-%d")
    tickers = list(MACRO_TICKERS.keys())
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    macro = raw["Close"].copy()
    rename = {k: v for k, v in MACRO_TICKERS.items()}
    macro.rename(columns=rename, inplace=True)
    macro.dropna(how="all", inplace=True)
    return macro


def build_features(prices: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer features used for regime detection:
      - Rolling returns & volatility of SPY
      - Yield spread (10Y - 3M) as recession signal
      - VIX level and 20-day change
      - Dollar index momentum
      - Gold/Oil ratio
    """
    feat = pd.DataFrame(index=prices.index)

    # SPY returns and volatility
    spy = prices["SPY"].dropna()
    feat["spy_ret_1m"]  = spy.pct_change(21)
    feat["spy_ret_3m"]  = spy.pct_change(63)
    feat["spy_vol_1m"]  = spy.pct_change().rolling(21).std() * np.sqrt(252)

    # VIX
    feat["vix_level"]   = prices["VIX"]
    feat["vix_chg_1m"]  = prices["VIX"].pct_change(21)

    # Yield spread (inverted = risk of recession)
    if "10Y_yield" in macro.columns and "3M_yield" in macro.columns:
        feat["yield_spread"] = macro["10Y_yield"] - macro["3M_yield"]

    # Dollar momentum
    if "DXY" in macro.columns:
        feat["dxy_mom"] = macro["DXY"].pct_change(21)

    # Gold / Oil ratio (risk-off signal)
    if "Gold_futures" in macro.columns and "Oil_futures" in macro.columns:
        feat["gold_oil"] = macro["Gold_futures"] / macro["Oil_futures"].replace(0, np.nan)

    feat.dropna(inplace=True)
    return feat


if __name__ == "__main__":
    print("Downloading data...")
    prices = download_prices()
    macro  = download_macro()
    feat   = build_features(prices, macro)
    prices.to_parquet("../data/prices.parquet")
    macro.to_parquet("../data/macro.parquet")
    feat.to_parquet("../data/features.parquet")
    print(f"Saved. Features shape: {feat.shape}")
    print(feat.tail())
