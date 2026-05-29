"""Renewable Integration Agent — quantile forecasts of green-share availability.

Uses a small ensemble of gradient-boosted quantile regressors (LightGBM if
available, scikit-learn `GradientBoostingRegressor` otherwise) over a
weather feature window.

Outputs `q10/q50/q90` of the *renewable share* in the next H quarter-hours,
which is consumed by the price agent's reward to encourage charging during
green-rich windows.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb  # type: ignore
    _HAS_LGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor
    _HAS_LGB = False


WEATHER_FEATURES = [
    "temp_c", "irradiance_wm2", "wind_cf", "lmp_usd_mwh",
    "grid_load_mw", "renewable_share",
]


@dataclass
class RenewableConfig:
    horizon: int = 96
    quantiles: Sequence[float] = (0.1, 0.5, 0.9)
    n_estimators: int = 200
    max_depth: int = 6
    learning_rate: float = 0.05
    min_child_samples: int = 30


def _make_supervised(
    signals: pd.DataFrame, history_len: int, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    df = signals.sort_values("ts").reset_index(drop=True).copy()
    for h in [1, 4, 24, 96]:
        df[f"renew_lag{h}"] = df["renewable_share"].shift(h)
    df["hour"] = df["ts"].dt.hour + df["ts"].dt.minute / 60.0
    df["dow"] = df["ts"].dt.dayofweek
    df = df.fillna(0.0)
    feat_cols = WEATHER_FEATURES + [f"renew_lag{h}" for h in [1, 4, 24, 96]] + ["hour", "dow"]
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df["renewable_share"].shift(-horizon).fillna(0.0).to_numpy(dtype=np.float32)
    return X[history_len:-horizon], y[history_len:-horizon]


class RenewableForecaster:
    """Quantile regressor ensemble for renewable share."""

    def __init__(self, config: RenewableConfig | None = None):
        self.cfg = config or RenewableConfig()
        self._models: dict[float, object] = {}

    def fit(self, signals: pd.DataFrame, history_len: int = 96) -> None:
        X, y = _make_supervised(signals, history_len, self.cfg.horizon)
        for q in self.cfg.quantiles:
            if _HAS_LGB:
                model = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=q,
                    n_estimators=self.cfg.n_estimators,
                    max_depth=self.cfg.max_depth,
                    learning_rate=self.cfg.learning_rate,
                    min_child_samples=self.cfg.min_child_samples,
                    verbosity=-1,
                )
            else:
                model = GradientBoostingRegressor(
                    loss="quantile",
                    alpha=q,
                    n_estimators=self.cfg.n_estimators,
                    max_depth=self.cfg.max_depth,
                    learning_rate=self.cfg.learning_rate,
                )
            model.fit(X, y)
            self._models[q] = model

    def predict(self, signals: pd.DataFrame, history_len: int = 96) -> dict[str, np.ndarray]:
        X, _ = _make_supervised(signals, history_len, self.cfg.horizon)
        out = {f"q{int(q * 100):02d}": self._models[q].predict(X) for q in self.cfg.quantiles}
        return out


__all__ = ["RenewableForecaster", "RenewableConfig", "WEATHER_FEATURES"]
