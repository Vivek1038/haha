"""Demand Forecasting Agent backed by the compact TFT.

This module exposes a small `DemandForecaster` class that is the only
interface the rest of ChargeMind depends on. It owns:

  * a feature builder (`build_window`)
  * an offline `fit` loop
  * an online `predict` that returns quantile demand forecasts as numpy
    arrays for direct consumption by the RL state encoder.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from chargemind.models.tft import TFT, TFTConfig, quantile_loss


PAST_FEATURES = [
    "energy_kwh_lag1", "energy_kwh_lag96", "energy_kwh_roll24",
    "ext_temp_c", "ext_irr_wm2", "ext_renewable_share",
    "ext_grid_load_mw", "ext_lmp_usd_mwh",
]
FUTURE_FEATURES = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]
STATIC_FEATURES = [
    "n_chargers", "kw_per_port", "transformer_kva",
]


@dataclass
class ForecastBatch:
    past: torch.Tensor   # (B, T, P)
    future: torch.Tensor # (B, H, F)
    static: torch.Tensor # (B, S)
    target: torch.Tensor # (B, H)


def _cyclic(values: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    rad = 2 * np.pi * values / period
    return np.sin(rad), np.cos(rad)


def aggregate_to_grid(
    sessions: pd.DataFrame, freq: str = "15min", on: str = "station_id"
) -> pd.DataFrame:
    """Pivot raw sessions into a (station, time) demand grid in kWh per slot."""
    df = sessions.copy()
    df["start_ts"] = pd.to_datetime(df["start_ts"], utc=True)
    df["slot"] = df["start_ts"].dt.floor(freq)
    grid = (
        df.groupby([on, "slot"], as_index=False)["energy_kwh"].sum()
          .rename(columns={"slot": "ts", "energy_kwh": "demand_kwh"})
    )
    return grid


def build_windows(
    grid: pd.DataFrame,
    static: pd.DataFrame,
    history_len: int = 96,
    horizon: int = 96,
    max_windows_per_station: int = 200,
) -> ForecastBatch:
    """Construct supervised windows from a (station, ts) demand grid."""
    grid = grid.sort_values(["station_id", "ts"]).reset_index(drop=True)
    grid["energy_kwh_lag1"] = grid.groupby("station_id")["demand_kwh"].shift(1)
    grid["energy_kwh_lag96"] = grid.groupby("station_id")["demand_kwh"].shift(96)
    grid["energy_kwh_roll24"] = (
        grid.groupby("station_id")["demand_kwh"]
            .shift(1).rolling(96, min_periods=1).mean()
    )
    grid = grid.merge(static, on="station_id", how="left")
    grid["hour"] = grid["ts"].dt.hour + grid["ts"].dt.minute / 60.0
    grid["dow"] = grid["ts"].dt.dayofweek
    grid["hour_sin"], grid["hour_cos"] = _cyclic(grid["hour"].to_numpy(), 24)
    grid["dow_sin"], grid["dow_cos"] = _cyclic(grid["dow"].to_numpy(), 7)

    # ensure ext_* columns exist
    for col in ["ext_temp_c", "ext_irr_wm2", "ext_renewable_share",
                "ext_grid_load_mw", "ext_lmp_usd_mwh"]:
        if col not in grid.columns:
            grid[col] = 0.0

    grid = grid.fillna(0.0)

    past_arrs, fut_arrs, stat_arrs, tgt_arrs = [], [], [], []
    for sid, g in grid.groupby("station_id"):
        if len(g) < history_len + horizon + 1:
            continue
        g = g.reset_index(drop=True)
        starts = np.linspace(0, len(g) - history_len - horizon - 1,
                             num=min(max_windows_per_station,
                                     len(g) - history_len - horizon),
                             dtype=int)
        for s in starts:
            past = g.loc[s:s + history_len - 1, PAST_FEATURES].to_numpy(dtype=np.float32)
            fut = g.loc[s + history_len:s + history_len + horizon - 1,
                        FUTURE_FEATURES].to_numpy(dtype=np.float32)
            stat = g.loc[s, STATIC_FEATURES].to_numpy(dtype=np.float32)
            tgt = g.loc[s + history_len:s + history_len + horizon - 1,
                        "demand_kwh"].to_numpy(dtype=np.float32)
            past_arrs.append(past)
            fut_arrs.append(fut)
            stat_arrs.append(stat)
            tgt_arrs.append(tgt)

    if not past_arrs:
        raise ValueError("No supervised windows could be built — series too short.")

    return ForecastBatch(
        past=torch.from_numpy(np.stack(past_arrs)),
        future=torch.from_numpy(np.stack(fut_arrs)),
        static=torch.from_numpy(np.stack(stat_arrs)),
        target=torch.from_numpy(np.stack(tgt_arrs)),
    )


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class DemandForecaster:
    """Thin wrapper bundling TFT model + feature builder + fit/predict."""

    def __init__(self, config: TFTConfig | None = None, device: str = "cpu"):
        self.cfg = config or TFTConfig(
            n_past_features=len(PAST_FEATURES),
            n_future_features=len(FUTURE_FEATURES),
            n_static_features=len(STATIC_FEATURES),
        )
        self.device = device
        self.model = TFT(self.cfg).to(device)

    # ------------------------- training -------------------------

    def fit(
        self,
        batch: ForecastBatch,
        epochs: int = 5,
        lr: float = 1e-3,
        batch_size: int = 64,
        verbose: bool = True,
    ) -> list[float]:
        ds = TensorDataset(batch.past, batch.future, batch.static, batch.target)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        history = []
        for ep in range(epochs):
            self.model.train()
            losses = []
            for past, fut, stat, tgt in loader:
                past, fut, stat, tgt = (
                    past.to(self.device), fut.to(self.device),
                    stat.to(self.device), tgt.to(self.device),
                )
                pred, _ = self.model(past, fut, stat)
                loss = quantile_loss(pred, tgt, self.cfg.quantiles)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
            mean_loss = float(np.mean(losses))
            history.append(mean_loss)
            if verbose:
                print(f"epoch {ep + 1:02d}/{epochs}  pinball={mean_loss:.5f}")
        return history

    # ------------------------- inference -------------------------

    @torch.no_grad()
    def predict(self, batch: ForecastBatch) -> dict[str, np.ndarray]:
        self.model.eval()
        pred, info = self.model(
            batch.past.to(self.device),
            batch.future.to(self.device),
            batch.static.to(self.device),
        )
        pred_np = pred.cpu().numpy()  # (B, H, Q)
        return {
            "q10": pred_np[..., 0],
            "q50": pred_np[..., 1],
            "q90": pred_np[..., 2],
            "attention": info["attention_weights"].cpu().numpy(),
            "var_weights_past": info["past_var_weights"].cpu().numpy(),
        }


__all__ = [
    "DemandForecaster",
    "ForecastBatch",
    "PAST_FEATURES",
    "FUTURE_FEATURES",
    "STATIC_FEATURES",
    "build_windows",
    "aggregate_to_grid",
]
