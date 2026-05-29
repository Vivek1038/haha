"""Realistic synthetic generator for EV charging sessions.

Implements a non-homogeneous Poisson arrival process driven by:

    lambda_i(t) = lambda^base_i * s_dow(t) * s_hod(t) * f_temp(T) * (1 + eta_traffic)

with per-user log-price elasticity, lognormal energy delivery, vehicle/battery
heterogeneity and weather/grid covariates. Designed to be vectorised and to
scale to ~10M sessions on a single workstation in a few minutes (Python) or
across a Spark cluster (chargemind/data/spark.py).

References
----------
* Almaghrebi, Aljarrah & Alahmad (2020) "Data-driven approaches for predicting
  EV charging demand."
* Lee, Li & Low (2019) "ACN-Sim: An open-source simulator for EV charging
  research."
"""
from __future__ import annotations

import dataclasses
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VEHICLE_MIX = {
    # name              (battery_kwh,  max_kw,  share)
    "tesla_model_3":    (75.0,         250.0,   0.18),
    "tesla_model_y":    (82.0,         250.0,   0.20),
    "nissan_leaf":      (40.0,         50.0,    0.06),
    "hyundai_ioniq5":   (77.0,         235.0,   0.10),
    "kia_ev6":          (77.0,         235.0,   0.06),
    "vw_id4":           (82.0,         150.0,   0.05),
    "ford_mustang_me":  (88.0,         150.0,   0.04),
    "tata_nexon_ev":    (40.5,         50.0,    0.10),
    "mg_zs_ev":         (50.0,         76.0,    0.05),
    "byd_atto3":        (60.5,         88.0,    0.08),
    "mahindra_xuv400":  (39.4,         50.0,    0.04),
    "rivian_r1t":       (135.0,        220.0,   0.02),
    "fleet_truck_megc": (300.0,        750.0,   0.02),
}

STATION_TYPES = {
    # type,        n_chargers, kw_per_port, transformer_kva, share
    "highway":     (8,         150.0,       1500.0,          0.20),
    "urban_dcfc":  (4,         50.0,        500.0,           0.30),
    "workplace":   (10,        22.0,        400.0,           0.25),
    "retail":      (4,         50.0,        500.0,           0.15),
    "fleet_depot": (20,        180.0,       3500.0,          0.05),
    "rural":       (2,         50.0,        250.0,           0.05),
}

CITY_CENTROIDS = [
    # rough lat, lon, name, weight
    (12.97, 77.59, "Bengaluru",       0.12),
    (28.61, 77.21, "Delhi-NCR",       0.13),
    (19.07, 72.87, "Mumbai",          0.10),
    (13.08, 80.27, "Chennai",         0.07),
    (17.39, 78.48, "Hyderabad",       0.07),
    (22.57, 88.36, "Kolkata",         0.05),
    (37.77, -122.41, "San Francisco", 0.08),
    (34.05, -118.24, "Los Angeles",   0.07),
    (40.71, -74.00, "New York",       0.07),
    (51.50, -0.12,  "London",         0.06),
    (52.52, 13.40,  "Berlin",         0.05),
    (35.67, 139.65, "Tokyo",          0.06),
    (1.35, 103.81,  "Singapore",      0.03),
    (-33.86, 151.20,"Sydney",         0.04),
]


@dataclass
class SynthConfig:
    """All knobs for the synthetic generator."""

    rows: int = 1_000_000
    n_users: int = 120_000
    n_stations: int = 1_500
    start_date: str = "2022-01-01"
    end_date: str = "2026-05-01"
    seed: int = 42
    region_mix_seed: int = 7
    chunk_size: int = 250_000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _hod_intensity(hour: np.ndarray) -> np.ndarray:
    """Bimodal weekday-flavoured hour-of-day intensity (peaks 9am, 7pm)."""
    morning = np.exp(-0.5 * ((hour - 9) / 1.6) ** 2)
    evening = np.exp(-0.5 * ((hour - 19) / 1.8) ** 2)
    base = 0.25
    return base + 0.9 * morning + 1.4 * evening


def _dow_intensity(dow: np.ndarray) -> np.ndarray:
    """Lower demand on weekends; small Monday spike."""
    base = np.array([1.10, 1.00, 1.00, 1.02, 1.05, 0.85, 0.78])
    return base[dow]


def _temp_factor(temp_c: np.ndarray) -> np.ndarray:
    """Battery preconditioning + HVAC load: U-shaped energy multiplier."""
    return 1.0 + 0.012 * (temp_c - 20.0) ** 2 / 40.0


# ---------------------------------------------------------------------------
# Stations / users / external signals
# ---------------------------------------------------------------------------


def generate_stations(cfg: SynthConfig) -> pd.DataFrame:
    rng = _rng(cfg.region_mix_seed)
    n = cfg.n_stations
    types = list(STATION_TYPES.keys())
    type_p = np.array([v[3] for v in STATION_TYPES.values()])
    type_p = type_p / type_p.sum()

    station_type = rng.choice(types, size=n, p=type_p)
    n_chargers = np.array([STATION_TYPES[t][0] for t in station_type])
    kw_port = np.array([STATION_TYPES[t][1] for t in station_type])
    kva = np.array([STATION_TYPES[t][2] for t in station_type])

    # geographic placement
    weights = np.array([c[3] for c in CITY_CENTROIDS])
    weights = weights / weights.sum()
    city_idx = rng.choice(len(CITY_CENTROIDS), size=n, p=weights)
    lat = np.array([CITY_CENTROIDS[i][0] for i in city_idx]) + rng.normal(0, 0.15, n)
    lon = np.array([CITY_CENTROIDS[i][1] for i in city_idx]) + rng.normal(0, 0.15, n)
    city = np.array([CITY_CENTROIDS[i][2] for i in city_idx])

    cpos = ["Tesla", "ChargePoint", "TataPowerEZ", "BPPulse", "ShellRecharge", "Ionity", "EVgo"]
    cpo = rng.choice(cpos, size=n)

    return pd.DataFrame({
        "station_id": np.arange(n, dtype=np.int32),
        "station_type": station_type,
        "n_chargers": n_chargers.astype(np.int16),
        "kw_per_port": kw_port.astype(np.float32),
        "transformer_kva": kva.astype(np.float32),
        "lat": lat.astype(np.float32),
        "lon": lon.astype(np.float32),
        "city": city,
        "cpo": cpo,
        "opening_year": rng.integers(2018, 2025, size=n).astype(np.int16),
    })


def generate_users(cfg: SynthConfig) -> pd.DataFrame:
    rng = _rng(cfg.seed + 1)
    n = cfg.n_users
    veh_names = list(VEHICLE_MIX.keys())
    veh_p = np.array([v[2] for v in VEHICLE_MIX.values()])
    veh_p = veh_p / veh_p.sum()

    veh_idx = rng.choice(len(veh_names), size=n, p=veh_p)
    vehicle = np.array(veh_names)[veh_idx]
    battery = np.array([VEHICLE_MIX[v][0] for v in vehicle], dtype=np.float32)

    # behavioural latent factors
    price_sensitivity = rng.beta(2.0, 5.0, size=n).astype(np.float32)  # 0=insensitive
    green_pref = rng.beta(2.0, 4.0, size=n).astype(np.float32)
    fleet_flag = rng.random(n) < 0.06

    return pd.DataFrame({
        "user_id": np.arange(n, dtype=np.int32),
        "vehicle_type": vehicle,
        "battery_kwh": battery,
        "vehicle_age_yrs": rng.integers(0, 6, size=n).astype(np.int8),
        "price_sensitivity": price_sensitivity,
        "green_preference": green_pref,
        "fleet_flag": fleet_flag,
        "home_zip": rng.integers(10_000, 99_999, size=n).astype(np.int32),
    })


def generate_external_signals(cfg: SynthConfig, freq: str = "15min") -> pd.DataFrame:
    """Coarse global signal dataframe: 15-min grid-level covariates."""
    rng = _rng(cfg.seed + 2)
    idx = pd.date_range(cfg.start_date, cfg.end_date, freq=freq, tz="UTC")
    n = len(idx)
    hod = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0
    doy = idx.dayofyear.to_numpy()

    # temperature: yearly + daily cycle + noise
    season = 12.0 * np.sin(2 * np.pi * (doy - 80) / 365.25)
    daily = 6.0 * np.sin(2 * np.pi * (hod - 6) / 24.0)
    temp = 20.0 + season + daily + rng.normal(0, 2.0, n)

    # solar irradiance: zero at night, gaussian by hour
    irr = np.where(
        (hod > 6) & (hod < 19),
        np.exp(-0.5 * ((hod - 12.5) / 3.0) ** 2) * (700 + rng.normal(0, 80, n)),
        0.0,
    ).clip(min=0)
    cloud = rng.beta(2, 2, size=n)
    irr = irr * (1.0 - 0.6 * cloud)

    wind_cf = (0.25 + 0.10 * np.sin(2 * np.pi * doy / 365.25)
               + 0.15 * rng.normal(0, 1, n)).clip(0.02, 0.95)

    # wholesale LMP: daily duck-curve shape + noise
    lmp_base = 40 + 30 * np.sin(2 * np.pi * (hod - 18) / 24.0)
    lmp = lmp_base + rng.normal(0, 8, n)
    lmp = np.maximum(lmp, -20.0)  # negative pricing possible

    # grid load (MW) — proxy
    grid_load = 22000 + 4000 * np.sin(2 * np.pi * (hod - 18) / 24.0) + rng.normal(0, 600, n)

    renew_share = (0.55 * irr / 700 + 0.45 * wind_cf).clip(0, 0.95)

    holiday_flag = ((idx.month == 12) & (idx.day == 25)) | \
                   ((idx.month == 1) & (idx.day == 1)) | \
                   ((idx.month == 11) & (idx.day == 1))    # Diwali proxy
    traffic = 0.6 + 0.5 * np.exp(-0.5 * ((hod - 9) / 2) ** 2) \
              + 0.7 * np.exp(-0.5 * ((hod - 18) / 2) ** 2) \
              + rng.normal(0, 0.06, n)

    return pd.DataFrame({
        "ts": idx,
        "temp_c": temp.astype(np.float32),
        "irradiance_wm2": irr.astype(np.float32),
        "wind_cf": wind_cf.astype(np.float32),
        "lmp_usd_mwh": lmp.astype(np.float32),
        "grid_load_mw": grid_load.astype(np.float32),
        "renewable_share": renew_share.astype(np.float32),
        "traffic_index": traffic.astype(np.float32),
        "holiday_flag": holiday_flag,
    })


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


def _sample_sessions_chunk(
    n: int,
    stations: pd.DataFrame,
    users: pd.DataFrame,
    signals: pd.DataFrame,
    rng: np.random.Generator,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> pd.DataFrame:
    """Vectorised draw of `n` charging sessions."""
    # 1) draw start timestamps with non-homogeneous Poisson via inverse-cdf
    seconds = (end_ts - start_ts).total_seconds()

    # build coarse hourly intensity over the horizon for sampling
    sig = signals.copy()
    sig["hour"] = sig["ts"].dt.hour + sig["ts"].dt.minute / 60.0
    sig["dow"] = sig["ts"].dt.dayofweek
    hour_int = _hod_intensity(sig["hour"].to_numpy())
    dow_int = _dow_intensity(sig["dow"].to_numpy())
    holiday_mult = np.where(sig["holiday_flag"].to_numpy(), 1.4, 1.0)
    intensity = hour_int * dow_int * (0.6 + 0.5 * sig["traffic_index"].to_numpy()) * holiday_mult
    cdf = np.cumsum(intensity)
    cdf = cdf / cdf[-1]
    u = rng.random(n)
    bins = np.searchsorted(cdf, u)
    bins = np.clip(bins, 0, len(sig) - 1)
    base_ts = sig["ts"].to_numpy()[bins]
    jitter_ms = rng.integers(0, 15 * 60_000, size=n)
    start_ts_arr = base_ts + jitter_ms.astype("timedelta64[ms]")

    # 2) pick station and user
    station_idx = rng.integers(0, len(stations), size=n)
    user_idx = rng.integers(0, len(users), size=n)

    sta = stations.iloc[station_idx].reset_index(drop=True)
    usr = users.iloc[user_idx].reset_index(drop=True)
    sg = sig.iloc[bins].reset_index(drop=True)

    # 3) energy delivered ~ LogNormal calibrated by SoC start, vehicle, temp
    soc_start = rng.beta(2, 5, size=n) * 80 + 5  # 5–85
    soc_target = soc_start + rng.uniform(15, 75, size=n)
    soc_target = np.minimum(soc_target, 100)
    soc_delta = soc_target - soc_start
    energy_nominal = (soc_delta / 100.0) * usr["battery_kwh"].to_numpy()
    energy_nominal *= _temp_factor(sg["temp_c"].to_numpy())
    energy = np.exp(rng.normal(np.log(np.maximum(energy_nominal, 0.5)), 0.18))
    energy = np.minimum(energy, usr["battery_kwh"].to_numpy() * 1.05)

    # 4) tariff with elasticity-aware logic
    base_tariff = 0.05 + 0.0006 * sg["lmp_usd_mwh"].to_numpy()  # cost-plus floor
    peakiness = (1.0 - sg["renewable_share"].to_numpy()) * 0.6
    base_tariff = base_tariff + 0.10 * peakiness
    regimes = rng.choice(["flat", "tou", "dynamic"], size=n, p=[0.40, 0.40, 0.20])
    tariff = base_tariff.copy()
    tariff[regimes == "flat"] = 0.32
    tariff[regimes == "tou"] = np.where(
        (sg["hour"].to_numpy()[regimes == "tou"] >= 17)
        & (sg["hour"].to_numpy()[regimes == "tou"] < 22),
        0.45,
        0.22,
    )
    # dynamic regime: cost-plus + spread
    tariff[regimes == "dynamic"] = base_tariff[regimes == "dynamic"] + rng.normal(0.0, 0.03, (regimes == "dynamic").sum())
    tariff = np.clip(tariff, 0.05, 2.5)

    # 5) elasticity → adjust energy purchased
    eps = 0.4 + 1.2 * usr["price_sensitivity"].to_numpy()
    avg_price = 0.32
    energy = energy * (avg_price / tariff) ** eps
    energy = np.clip(energy, 0.5, usr["battery_kwh"].to_numpy() * 1.05)

    # 6) duration & wait time
    avg_kw = np.minimum(sta["kw_per_port"].to_numpy(),
                        np.where(usr["vehicle_type"].to_numpy() == "fleet_truck_megc", 750.0, 250.0))
    duration_min = 60.0 * energy / np.maximum(avg_kw * 0.85, 5.0)
    plug_duration = duration_min + rng.exponential(8.0, size=n)  # idle after charge
    end_ts_arr = start_ts_arr + (plug_duration * 60_000).astype("timedelta64[ms]")
    queue_factor = np.clip((sta["n_chargers"].to_numpy() - 4) / 8.0, 0.05, 1.0)
    wait_time = rng.exponential(scale=4.0 / queue_factor, size=n).clip(0, 60)

    # 7) cancelled if elasticity-trimmed energy is tiny
    cancelled = energy < 1.0
    payment = rng.choice(["app", "rfid", "cc"], size=n, p=[0.55, 0.30, 0.15])

    return pd.DataFrame({
        "session_id": [uuid.uuid4().hex for _ in range(n)],
        "user_id": usr["user_id"].to_numpy(),
        "station_id": sta["station_id"].to_numpy(),
        "connector_id": rng.integers(1, sta["n_chargers"].to_numpy() + 1).astype(np.int8),
        "start_ts": start_ts_arr,
        "end_ts": end_ts_arr,
        "plug_duration_min": plug_duration.astype(np.float32),
        "energy_kwh": energy.astype(np.float32),
        "avg_power_kw": avg_kw.astype(np.float32),
        "soc_start_pct": soc_start.astype(np.int8),
        "soc_end_pct": np.clip(soc_start + (energy / usr["battery_kwh"].to_numpy()) * 100, 0, 100).astype(np.int8),
        "tariff_usd_kwh": tariff.astype(np.float32),
        "tariff_regime": regimes,
        "payment_method": payment,
        "cancelled_flag": cancelled,
        "wait_time_min": wait_time.astype(np.float32),
        # joinable contextual snapshot
        "ext_temp_c": sg["temp_c"].to_numpy().astype(np.float32),
        "ext_irr_wm2": sg["irradiance_wm2"].to_numpy().astype(np.float32),
        "ext_lmp_usd_mwh": sg["lmp_usd_mwh"].to_numpy().astype(np.float32),
        "ext_renewable_share": sg["renewable_share"].to_numpy().astype(np.float32),
        "ext_grid_load_mw": sg["grid_load_mw"].to_numpy().astype(np.float32),
        "ext_traffic_index": sg["traffic_index"].to_numpy().astype(np.float32),
        "ext_holiday_flag": sg["holiday_flag"].to_numpy(),
    })


def generate_sessions(cfg: SynthConfig) -> Iterable[pd.DataFrame]:
    """Yield chunks of session DataFrames totalling cfg.rows."""
    stations = generate_stations(cfg)
    users = generate_users(cfg)
    signals = generate_external_signals(cfg)
    rng = _rng(cfg.seed)
    start_ts = pd.Timestamp(cfg.start_date, tz="UTC")
    end_ts = pd.Timestamp(cfg.end_date, tz="UTC")

    remaining = cfg.rows
    while remaining > 0:
        n = min(cfg.chunk_size, remaining)
        chunk = _sample_sessions_chunk(n, stations, users, signals, rng, start_ts, end_ts)
        remaining -= n
        yield chunk


__all__ = [
    "SynthConfig",
    "VEHICLE_MIX",
    "STATION_TYPES",
    "CITY_CENTROIDS",
    "generate_stations",
    "generate_users",
    "generate_external_signals",
    "generate_sessions",
]
