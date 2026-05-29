"""Smoke tests for evaluation metrics."""
import numpy as np

from chargemind.eval.metrics import (
    crps_quantile,
    forecast_metrics,
    grid_metrics,
    mae,
    mape,
    pinball,
    pricing_metrics,
    rmse,
    theil_index,
    user_metrics,
)


def test_basic_forecast_metrics():
    y = np.array([10.0, 20.0, 30.0])
    p = np.array([11.0, 19.0, 31.0])
    assert mae(y, p) == 1.0
    assert rmse(y, p) == 1.0
    assert mape(y, p) > 0


def test_forecast_metrics_with_quantiles():
    y = np.array([10.0, 20.0, 30.0])
    q = {"q10": np.array([8.0, 18.0, 28.0]),
         "q50": np.array([10.0, 20.0, 30.0]),
         "q90": np.array([12.0, 22.0, 32.0])}
    out = forecast_metrics(y, q)
    assert "crps" in out
    assert "pinball_q50" in out
    assert out["mae"] == 0.0  # median is exact


def test_pricing_uplift():
    base = np.array([100.0, 100.0, 100.0])
    ours = np.array([110.0, 110.0, 110.0])
    pm = pricing_metrics(base, ours, base, ours)
    assert abs(pm["revenue_uplift_pct"] - 10.0) < 1e-6


def test_grid_metrics_violations():
    ratio = np.array([0.4, 0.6, 0.95, 1.05])
    g = grid_metrics(ratio, hard_cap_ratio=1.0)
    assert g["hard_violations"] == 1
    assert g["peak_to_average_ratio"] > 1.0


def test_user_metrics_and_theil():
    waits = np.array([3, 5, 7, 10, 12, 30])
    aband = np.array([0, 0, 0, 0, 0, 1])
    out = user_metrics(waits, aband, prices_paid=np.array([0.3, 0.3, 0.4, 0.4, 0.5, 0.5]))
    assert out["wait_p90_min"] >= 12
    assert out["abandonment_rate"] == 1 / 6
    assert out["price_theil"] >= 0
    assert theil_index(np.array([1.0, 1.0, 1.0])) < 1e-6


def test_pinball_basic():
    y = np.array([0.0, 0.0])
    p = np.array([1.0, -1.0])
    val = pinball(y, p, q=0.5)
    assert val > 0
