"""Evaluation metrics for ChargeMind.

Grouped into four families that mirror the paper's evaluation framework:

* forecast_metrics  : MAE, RMSE, MAPE, pinball loss, CRPS
* pricing_metrics   : revenue uplift, gross margin, churn proxy
* grid_metrics      : peak-to-average ratio, transformer LoL, violations
* user_metrics      : NPS, wait-time p90, abandonment rate, fairness Theil
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# forecasting
# ---------------------------------------------------------------------------


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-3) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100)


def pinball(y_true: np.ndarray, y_pred_q: np.ndarray, q: float) -> float:
    e = y_true - y_pred_q
    return float(np.mean(np.maximum(q * e, (q - 1) * e)))


def crps_quantile(y_true: np.ndarray, q_pred: dict[str, np.ndarray]) -> float:
    """Approximate CRPS from a dict of quantile predictions {q10,q50,q90,...}."""
    qs = []
    preds = []
    for k, v in q_pred.items():
        if k.startswith("q") and k[1:].isdigit():
            qs.append(int(k[1:]) / 100.0)
            preds.append(v)
    qs = np.asarray(qs)
    preds = np.stack(preds, axis=-1)
    losses = []
    for i, q in enumerate(qs):
        e = y_true - preds[..., i]
        losses.append(np.maximum(q * e, (q - 1) * e))
    return float(np.mean(np.stack(losses, axis=-1)) * 2.0)


def forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray | dict[str, np.ndarray]) -> dict[str, float]:
    if isinstance(y_pred, dict):
        median = y_pred.get("q50", next(iter(y_pred.values())))
        out = {
            "mae": mae(y_true, median),
            "rmse": rmse(y_true, median),
            "mape": mape(y_true, median),
            "crps": crps_quantile(y_true, y_pred),
        }
        for q_name, q_val in y_pred.items():
            if q_name.startswith("q"):
                qf = int(q_name[1:]) / 100.0
                out[f"pinball_{q_name}"] = pinball(y_true, q_val, qf)
        return out
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }


# ---------------------------------------------------------------------------
# pricing
# ---------------------------------------------------------------------------


def pricing_metrics(
    revenue_baseline: np.ndarray,
    revenue_chargemind: np.ndarray,
    margin_baseline: np.ndarray,
    margin_chargemind: np.ndarray,
) -> dict[str, float]:
    rev_uplift = (revenue_chargemind.sum() / max(revenue_baseline.sum(), 1e-6) - 1.0) * 100
    margin_uplift = (margin_chargemind.sum() / max(margin_baseline.sum(), 1e-6) - 1.0) * 100
    return {
        "revenue_baseline_total": float(revenue_baseline.sum()),
        "revenue_chargemind_total": float(revenue_chargemind.sum()),
        "revenue_uplift_pct": float(rev_uplift),
        "margin_uplift_pct": float(margin_uplift),
    }


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------


def peak_to_average(load_kw_series: np.ndarray) -> float:
    return float(load_kw_series.max() / max(load_kw_series.mean(), 1e-6))


def transformer_loss_of_life(load_ratio_series: np.ndarray, dt_hours: float = 0.25) -> float:
    """Per-IEEE C57.91 simplified: aging acceleration ~ exp(15000/383 - 15000/(theta+273)).

    We approximate hot-spot temperature theta from load_ratio with
    theta ≈ 30 + 60 * ratio^1.6 (ambient + temp rise).
    """
    theta = 30.0 + 60.0 * np.clip(load_ratio_series, 0, 2.0) ** 1.6
    aging = np.exp(15000.0 / 383.0 - 15000.0 / (theta + 273.0))
    return float(aging.sum() * dt_hours)


def grid_metrics(load_ratio: np.ndarray, hard_cap_ratio: float = 1.0) -> dict[str, float]:
    par = peak_to_average(load_ratio)
    lol = transformer_loss_of_life(load_ratio)
    violations = int((load_ratio > hard_cap_ratio).sum())
    return {
        "peak_to_average_ratio": par,
        "loss_of_life_hours": lol,
        "hard_violations": violations,
        "max_ratio": float(load_ratio.max()),
        "mean_ratio": float(load_ratio.mean()),
    }


# ---------------------------------------------------------------------------
# user
# ---------------------------------------------------------------------------


def theil_index(values: np.ndarray) -> float:
    """Inequality measure in [0, +inf); 0 = perfect equality."""
    v = np.asarray(values, dtype=np.float64)
    v = v[v > 0]
    if len(v) == 0:
        return 0.0
    mu = v.mean()
    return float(np.mean((v / mu) * np.log(v / mu)))


def user_metrics(
    wait_minutes: np.ndarray,
    abandonment_flags: np.ndarray,
    nps_scores: np.ndarray | None = None,
    prices_paid: np.ndarray | None = None,
) -> dict[str, float]:
    out = {
        "wait_p50_min": float(np.percentile(wait_minutes, 50)),
        "wait_p90_min": float(np.percentile(wait_minutes, 90)),
        "abandonment_rate": float(abandonment_flags.mean()),
    }
    if nps_scores is not None:
        promoters = (nps_scores >= 9).mean() * 100
        detractors = (nps_scores <= 6).mean() * 100
        out["nps"] = float(promoters - detractors)
    if prices_paid is not None:
        out["price_theil"] = theil_index(prices_paid)
    return out


__all__ = [
    "mae", "rmse", "mape", "pinball", "crps_quantile",
    "forecast_metrics",
    "pricing_metrics",
    "peak_to_average", "transformer_loss_of_life",
    "grid_metrics",
    "theil_index", "user_metrics",
]
