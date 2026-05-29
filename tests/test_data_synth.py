"""Smoke tests for the synthetic data generator."""
from __future__ import annotations

import pandas as pd
import pytest

from chargemind.data import (
    SynthConfig,
    generate_external_signals,
    generate_sessions,
    generate_stations,
    generate_users,
)


def _cfg(rows: int = 1000):
    return SynthConfig(
        rows=rows,
        n_users=200,
        n_stations=10,
        start_date="2024-01-01",
        end_date="2024-01-15",
        seed=0,
        chunk_size=500,
    )


def test_users_schema():
    cfg = _cfg()
    df = generate_users(cfg)
    assert len(df) == cfg.n_users
    expected_cols = {
        "user_id", "vehicle_type", "battery_kwh", "vehicle_age_yrs",
        "price_sensitivity", "green_preference", "fleet_flag", "home_zip",
    }
    assert expected_cols.issubset(df.columns)
    assert df["price_sensitivity"].between(0, 1).all()
    assert df["green_preference"].between(0, 1).all()
    assert df["battery_kwh"].gt(0).all()


def test_stations_schema():
    cfg = _cfg()
    df = generate_stations(cfg)
    assert len(df) == cfg.n_stations
    expected_cols = {
        "station_id", "station_type", "n_chargers", "kw_per_port",
        "transformer_kva", "lat", "lon", "city", "cpo", "opening_year",
    }
    assert expected_cols.issubset(df.columns)
    assert df["n_chargers"].gt(0).all()
    assert df["transformer_kva"].gt(0).all()


def test_signals_monotonic_time():
    cfg = _cfg()
    sig = generate_external_signals(cfg)
    assert sig["ts"].is_monotonic_increasing
    # solar zero at midnight
    midnight = sig[sig["ts"].dt.hour.isin([0, 1, 2, 3])]
    assert midnight["irradiance_wm2"].max() < 100
    # renewable share bounded
    assert sig["renewable_share"].between(0, 1).all()


def test_sessions_chunks_and_columns():
    cfg = _cfg(rows=2500)
    chunks = list(generate_sessions(cfg))
    df = pd.concat(chunks, ignore_index=True)
    assert len(df) == cfg.rows
    expected = {
        "session_id", "user_id", "station_id", "start_ts", "end_ts",
        "energy_kwh", "tariff_usd_kwh", "ext_renewable_share",
    }
    assert expected.issubset(df.columns)
    assert df["energy_kwh"].gt(0).all()
    assert df["tariff_usd_kwh"].between(0.05, 2.5).all()
    assert df["start_ts"].lt(df["end_ts"]).all()
