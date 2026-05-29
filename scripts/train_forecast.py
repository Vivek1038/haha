#!/usr/bin/env python
"""Train the TFT-lite demand forecaster on a sessions parquet file.

  python scripts/train_forecast.py --data data/sessions.parquet --epochs 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rich.console import Console

from chargemind.agents.demand_forecaster_tft import (
    DemandForecaster, aggregate_to_grid, build_windows,
)
from chargemind.eval.metrics import forecast_metrics
from chargemind.utils.seed import set_seed

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="parquet file with sessions")
    p.add_argument("--stations-meta", default=None,
                   help="optional parquet with per-station static features")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--horizon", type=int, default=96)
    p.add_argument("--history", type=int, default=96)
    p.add_argument("--max-windows-per-station", type=int, default=20)
    p.add_argument("--out", default="checkpoints/tft.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    console.rule("[cyan]ChargeMind — TFT training")
    df = pd.read_parquet(args.data)
    console.log(f"loaded {len(df):,} sessions from {args.data}")

    # build (station, slot) demand grid
    grid = aggregate_to_grid(df, freq="15min")
    console.log(f"grid shape: {grid.shape}")

    # static metadata: derive from sessions if not supplied
    if args.stations_meta and Path(args.stations_meta).exists():
        static = pd.read_parquet(args.stations_meta)[
            ["station_id", "n_chargers", "kw_per_port", "transformer_kva"]
        ]
    else:
        # rough fallback
        sids = grid["station_id"].unique()
        static = pd.DataFrame({
            "station_id": sids,
            "n_chargers": 4,
            "kw_per_port": 50.0,
            "transformer_kva": 500.0,
        })

    # external context columns are optional; if missing they will default to 0
    ext_cols = [c for c in df.columns if c.startswith("ext_")]
    if ext_cols:
        ext_grid = (
            df.assign(slot=pd.to_datetime(df["start_ts"], utc=True).dt.floor("15min"))
              .groupby(["station_id", "slot"], as_index=False)[ext_cols].mean()
              .rename(columns={"slot": "ts"})
        )
        grid = grid.merge(ext_grid, on=["station_id", "ts"], how="left").fillna(0.0)

    batch = build_windows(grid, static, history_len=args.history,
                          horizon=args.horizon,
                          max_windows_per_station=args.max_windows_per_station)
    console.log(f"built {batch.target.shape[0]} supervised windows")

    forecaster = DemandForecaster(device=args.device)
    forecaster.cfg.hidden = args.hidden
    forecaster.cfg.history_len = args.history
    forecaster.cfg.horizon = args.horizon
    history = forecaster.fit(batch, epochs=args.epochs, lr=args.lr,
                             batch_size=args.batch_size)

    # quick in-sample metrics
    preds = forecaster.predict(batch)
    y_true = batch.target.cpu().numpy()
    metrics = forecast_metrics(y_true, preds)
    console.log(f"in-sample: {metrics}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": forecaster.model.state_dict(),
         "config": forecaster.cfg.__dict__,
         "history": history,
         "metrics": metrics},
        out,
    )
    console.log(f"saved checkpoint to {out}")


if __name__ == "__main__":
    main()
