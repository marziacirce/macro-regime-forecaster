# 📈 Macro Regime Forecaster

> **Unsupervised macro regime detection with Hidden Markov Models, paired with a dynamic asset allocation backtest (2005–2024).**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![hmmlearn](https://img.shields.io/badge/hmmlearn-0.3.2-orange)](https://hmmlearn.readthedocs.io)

---

## Overview

Financial markets operate in distinct macro regimes — periods of risk-on expansion, defensive contraction, and acute crisis — each with different return/volatility profiles. Identifying the current regime in real time enables smarter, adaptive portfolio allocation.

This project:
1. **Engineers macro features** from market prices and macro indicators (yield spread, VIX, momentum)
2. **Trains a Gaussian HMM** to discover latent market regimes in an unsupervised fashion
3. **Labels regimes** post-hoc (Bull / Bear / Crisis) based on VIX mean and return profile
4. **Runs a dynamic backtest** that tilts asset allocation according to the detected regime
5. **Compares performance** against a passive S&P 500 benchmark

---

## Results

| Metric | Regime Strategy | Benchmark (SPY) |
|---|---|---|
| **Ann. Return** | **15.37%** | 10.18% |
| **Ann. Volatility** | **9.31%** | 19.97% |
| **Sharpe Ratio** | **1.65** | 0.51 |
| **Max Drawdown** | **−18.1%** | −63.5% |

The regime-driven strategy achieves **3× the Sharpe ratio** of the passive benchmark by rotating defensively during detected Bear and Crisis regimes.

---

## Charts

### Regime Detection — S&P 500 with HMM Shading
![Regimes](results/regimes.png)

### Cumulative Returns vs. Benchmark
![Cumulative Returns](results/cumulative_returns.png)

### Time Spent in Each Regime
![Distribution](results/regime_distribution.png)

### Strategy Return by Regime
![By Regime](results/regime_returns.png)

---

## Methodology

### Feature Engineering
The HMM receives a set of daily features designed to capture the macro state:

| Feature | Description |
|---|---|
| `spy_ret_1m` | SPY 21-day rolling return |
| `spy_vol_1m` | SPY 21-day realised volatility (annualised) |
| `vix_level` | CBOE VIX daily close |
| `vix_chg_1m` | VIX 21-day change |
| `yield_spread` | 10Y minus 3M Treasury yield (recession signal) |
| `dxy_mom` | Dollar index 21-day momentum |
| `gold_oil` | Gold/Oil ratio (risk-off proxy) |

### Hidden Markov Model
A **Gaussian HMM** with full covariance is fit on standardised features using the Baum-Welch (EM) algorithm. The number of states is set to 3; regime labels are assigned after fitting:

- **Crisis** → state with highest mean VIX
- **Bull** → highest mean SPY return among the remaining states
- **Bear** → the remaining state

### Dynamic Allocation
Portfolio weights are updated daily based on the predicted regime:

| Regime | SPY | TLT | GLD | EEM |
|---|---|---|---|---|
| Bull | 60% | 10% | 10% | 20% |
| Bear | 20% | 40% | 30% | 10% |
| Crisis | 5% | 55% | 40% | 0% |

A transaction cost of **5 bps** per unit of weight change is applied to avoid overstating returns.

---

## Project Structure

```
macro-regime-forecaster/
├── src/
│   ├── data_loader.py      # Downloads prices (Yahoo) and macro data (FRED)
│   ├── regime_model.py     # GaussianHMM wrapper with auto-labelling
│   ├── allocation.py       # Backtest engine and performance metrics
│   └── visualize.py        # All charts
├── results/                # Output charts (auto-generated)
├── run.py                  # End-to-end pipeline
├── generate_demo_charts.py # Reproducible demo with synthetic data
└── requirements.txt
```

---

## Quickstart

```bash
# Clone
git clone https://github.com/marziacirce/macro-regime-forecaster.git
cd macro-regime-forecaster

# Install
pip install -r requirements.txt

# Run full pipeline (downloads live data via yfinance)
python run.py

# Or with custom date range
python run.py --start 2010-01-01 --end 2024-01-01

# Reproduce demo charts (no internet required)
python generate_demo_charts.py
```

---

## Limitations & Extensions

- HMM is memoryless beyond its hidden state; for longer-horizon forecasting, consider LSTM or Mamba architectures
- Regime persistence could be improved with a minimum holding period to reduce turnover
- The current feature set is US-centric; extending to EM macro indicators would improve EEM allocation
- Bayesian HMM (via `pomegranate`) would provide uncertainty estimates on regime probabilities

---

## Author

**Dr. Marzia Petrucci** — PhD in Mathematical Physics (USP) | Data Scientist at Raya Advisory

[![LinkedIn](https://img.shields.io/badge/LinkedIn-marzia--petrucci-blue?logo=linkedin)](https://www.linkedin.com/in/marzia-petrucci/)
[![GitHub](https://img.shields.io/badge/GitHub-marziacirce-black?logo=github)](https://github.com/marziacirce)

---

## License

MIT
