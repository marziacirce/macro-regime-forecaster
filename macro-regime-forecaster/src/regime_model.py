"""
regime_model.py
---------------
Hidden Markov Model for macro regime detection.

Regimes are learned unsupervised and then labelled post-hoc based on
the mean return and volatility of each hidden state:
  - Bull / Risk-On
  - Bear / Risk-Off
  - Crisis / High-Volatility
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


REGIME_COLORS = {
    "Bull":   "#2ECC71",
    "Bear":   "#E67E22",
    "Crisis": "#E74C3C",
    "Unknown": "#95A5A6",
}


class MacroRegimeModel:
    """
    Gaussian HMM trained on macro/market features.

    Parameters
    ----------
    n_regimes : int
        Number of hidden states (default 3).
    n_iter : int
        EM iterations for training.
    random_state : int
        Reproducibility seed.
    """

    def __init__(self, n_regimes: int = 3, n_iter: int = 200, random_state: int = 42):
        self.n_regimes = n_regimes
        self.n_iter = n_iter
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = GaussianHMM(
            n_components=n_regimes,
            covariance_type="full",
            n_iter=n_iter,
            random_state=random_state,
        )
        self.regime_labels: dict[int, str] = {}
        self.is_fitted = False

    def fit(self, features: pd.DataFrame, spy_returns: pd.Series | None = None) -> "MacroRegimeModel":
        """Fit HMM on scaled features."""
        X = self.scaler.fit_transform(features.values)
        self.model.fit(X)
        self.feature_names = list(features.columns)
        self.index = features.index

        # Label regimes based on VIX and SPY return if available
        hidden_states = self.model.predict(X)
        self._label_regimes(hidden_states, features, spy_returns)
        self.is_fitted = True
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Return regime labels as a Series."""
        X = self.scaler.transform(features.values)
        states = self.model.predict(X)
        labels = pd.Series(
            [self.regime_labels.get(s, "Unknown") for s in states],
            index=features.index,
            name="regime",
        )
        return labels

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return posterior probabilities for each regime."""
        X = self.scaler.transform(features.values)
        proba = self.model.predict_proba(X)
        cols = [self.regime_labels.get(i, f"State_{i}") for i in range(self.n_regimes)]
        return pd.DataFrame(proba, index=features.index, columns=cols)

    def _label_regimes(
        self,
        states: np.ndarray,
        features: pd.DataFrame,
        spy_returns: pd.Series | None,
    ) -> None:
        """
        Assign human-readable labels to hidden states.
        Logic:
          - Highest VIX mean  → Crisis
          - Negative SPY ret  → Bear
          - Remaining         → Bull
        """
        state_stats = {}
        for s in range(self.n_regimes):
            mask = states == s
            vix_mean = features["vix_level"].values[mask].mean() if "vix_level" in features else 20.0
            if spy_returns is not None:
                ret_mean = spy_returns.values[mask].mean()
            else:
                ret_mean = features["spy_ret_1m"].values[mask].mean() if "spy_ret_1m" in features else 0.0
            state_stats[s] = {"vix": vix_mean, "ret": ret_mean, "count": mask.sum()}

        # Sort by VIX descending
        by_vix = sorted(state_stats.keys(), key=lambda s: state_stats[s]["vix"], reverse=True)

        if self.n_regimes == 3:
            self.regime_labels[by_vix[0]] = "Crisis"
            # Between the remaining two, the one with higher return is Bull
            rest = by_vix[1:]
            bull_state = max(rest, key=lambda s: state_stats[s]["ret"])
            bear_state = min(rest, key=lambda s: state_stats[s]["ret"])
            self.regime_labels[bull_state] = "Bull"
            self.regime_labels[bear_state] = "Bear"
        else:
            for i, s in enumerate(by_vix):
                self.regime_labels[s] = f"State_{i}"

        print("Regime mapping:")
        for s, label in self.regime_labels.items():
            st = state_stats[s]
            print(f"  State {s} → {label:8s}  VIX mean={st['vix']:.1f}  "
                  f"SPY ret mean={st['ret']*100:.2f}%  N={st['count']}")


def train_and_evaluate(features: pd.DataFrame) -> tuple[MacroRegimeModel, pd.Series, pd.DataFrame]:
    """Convenience function: fit model, return model + labels + probabilities."""
    model = MacroRegimeModel(n_regimes=3)
    model.fit(features)
    labels = model.predict(features)
    proba  = model.predict_proba(features)
    return model, labels, proba


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import download_prices, download_macro, build_features

    prices  = download_prices()
    macro   = download_macro()
    features = build_features(prices, macro)

    model, labels, proba = train_and_evaluate(features)
    print("\nRegime distribution:")
    print(labels.value_counts())
