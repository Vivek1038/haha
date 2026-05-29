"""Plotting helpers used by the evaluation notebooks and run_simulation.py.

All functions return matplotlib Figure objects; they never call plt.show().
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

try:
    import matplotlib.pyplot as plt  # type: ignore
except ImportError:  # pragma: no cover
    plt = None  # type: ignore


def _need_mpl():
    if plt is None:
        raise ImportError("matplotlib is required for chargemind.eval.plots")


def plot_duck_curve(
    grid_load_mw: np.ndarray,
    ev_demand_mw: np.ndarray,
    hours: np.ndarray | None = None,
):
    _need_mpl()
    fig, ax = plt.subplots(figsize=(8, 4))
    if hours is None:
        hours = np.arange(len(grid_load_mw))
    ax.plot(hours, grid_load_mw, label="grid base load")
    ax.plot(hours, grid_load_mw + ev_demand_mw, label="with EV demand")
    ax.fill_between(hours, grid_load_mw, grid_load_mw + ev_demand_mw,
                    alpha=0.2, label="EV uplift")
    ax.set_xlabel("hour")
    ax.set_ylabel("MW")
    ax.set_title("Net load — the EV duck curve")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_renewable_mismatch(
    renewable_mw: np.ndarray,
    demand_mw: np.ndarray,
    hours: np.ndarray | None = None,
):
    _need_mpl()
    fig, ax = plt.subplots(figsize=(8, 4))
    if hours is None:
        hours = np.arange(len(renewable_mw))
    ax.plot(hours, renewable_mw, label="renewable supply")
    ax.plot(hours, demand_mw, label="EV demand")
    ax.fill_between(hours, np.minimum(renewable_mw, demand_mw),
                    renewable_mw, where=renewable_mw > demand_mw,
                    alpha=0.3, label="curtailed (lost) renewables")
    ax.set_xlabel("hour")
    ax.set_ylabel("MW")
    ax.set_title("Renewable–demand mismatch")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_price_quantity(prices: np.ndarray, quantities: np.ndarray, hours: np.ndarray):
    _need_mpl()
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(prices, quantities, c=hours, cmap="twilight", s=8)
    fig.colorbar(sc, ax=ax, label="hour of day")
    ax.set_xlabel("price ($/kWh)")
    ax.set_ylabel("kWh delivered")
    ax.set_title("Price–quantity scatter (elasticity proxy)")
    fig.tight_layout()
    return fig


def plot_training_curve(history: Sequence[dict], keys: tuple[str, ...] = ("mean_step_reward",)):
    _need_mpl()
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in keys:
        ys = [h.get(k) for h in history if k in h]
        ax.plot(ys, label=k)
    ax.set_xlabel("iter")
    ax.legend()
    ax.set_title("training curves")
    fig.tight_layout()
    return fig


__all__ = [
    "plot_duck_curve", "plot_renewable_mismatch",
    "plot_price_quantity", "plot_training_curve",
]
