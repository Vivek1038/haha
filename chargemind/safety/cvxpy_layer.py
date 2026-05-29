"""Differentiable safety projection for the price action vector.

Mathematical formulation
------------------------

Given a *proposed* price vector ``p_tilde`` from the policy, find the
nearest feasible price vector ``p`` minimising

    minimise   ‖p − p_tilde‖²
    subject to p_min ≤ p ≤ p_max
               |p_i − p_prev_i| ≤ Δ_p             (smoothness, C6)
               A · D̂(p) ≤ b                        (linearised feeder caps)
               |p_i − p_j| ≤ δ   ∀ similar i,j     (anti-discrimination, C5)

We linearise demand around the *current* price using the local elasticity
estimate D̂(p) ≈ D̂_0 · (1 − ε · (p − p_prev)/p_prev), so the feeder
constraints become linear in ``p``.

Two backends are provided:

* ``CvxpyLayerProjector`` — uses ``cvxpylayers`` to produce a *differentiable*
  projection that can be inserted as a head of the actor network. Falls back
  to a one-shot CVXPY solve if cvxpylayers is unavailable.
* ``ProjectorNumpy`` — pure-numpy iterative active-set fallback used in
  unit tests / when cvxpy is not installed.

The function ``project_prices`` dispatches to whichever backend works.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Optional dependencies — degrade gracefully
try:
    import cvxpy as cp  # type: ignore
    _HAS_CVXPY = True
except ImportError:
    _HAS_CVXPY = False

try:
    import torch
    from cvxpylayers.torch import CvxpyLayer  # type: ignore
    _HAS_CVXPYLAYERS = True
except Exception:
    _HAS_CVXPYLAYERS = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class SafetyConfig:
    n_stations: int
    p_min: float = 0.05
    p_max: float = 0.95
    delta_smooth: float = 0.10
    delta_fairness: float | None = None  # disable if None
    elasticity: float = 1.0


# ---------------------------------------------------------------------------
# CVXPY backend
# ---------------------------------------------------------------------------


def build_safety_layer(
    cfg: SafetyConfig,
    incidence: np.ndarray | None = None,
    cap_kw: np.ndarray | None = None,
):
    """Construct a differentiable CvxpyLayer (or a one-shot CVXPY problem).

    Parameters
    ----------
    cfg
        Safety configuration.
    incidence
        ``(n_buses, n_stations)`` matrix mapping station load → bus load. If
        ``None``, no feeder constraint is imposed.
    cap_kw
        ``(n_buses,)`` kW cap per bus. Required if ``incidence`` is given.
    """
    if not _HAS_CVXPY:
        return None

    n = cfg.n_stations
    p = cp.Variable(n)
    p_tilde = cp.Parameter(n)
    p_prev = cp.Parameter(n)
    nominal_load = cp.Parameter(n, nonneg=True)        # D̂_0 (kW)
    p_ref = cp.Parameter(n, nonneg=True)               # p_prev avg for elasticity

    # constraints
    constraints = [
        p >= cfg.p_min,
        p <= cfg.p_max,
        cp.abs(p - p_prev) <= cfg.delta_smooth,
    ]

    if incidence is not None and cap_kw is not None:
        # linearised demand: D ≈ nominal_load * (1 − ε * (p − p_ref) / p_ref)
        load = cp.multiply(nominal_load,
                           1.0 - cfg.elasticity * (p - p_ref) /
                           cp.maximum(p_ref, 1e-3))
        bus_load = incidence @ load
        constraints.append(bus_load <= cap_kw)

    if cfg.delta_fairness is not None:
        # all-pairs would be n^2; we use a banded constraint as a proxy.
        for i in range(n - 1):
            constraints.append(cp.abs(p[i] - p[i + 1]) <= cfg.delta_fairness)

    objective = cp.Minimize(cp.sum_squares(p - p_tilde))
    problem = cp.Problem(objective, constraints)

    if _HAS_CVXPYLAYERS:
        params = [p_tilde, p_prev, nominal_load, p_ref]
        layer = CvxpyLayer(problem, parameters=params, variables=[p])
        return {"layer": layer, "problem": problem,
                "params": params, "is_diff": True}

    return {"problem": problem,
            "p": p, "p_tilde": p_tilde, "p_prev": p_prev,
            "nominal_load": nominal_load, "p_ref": p_ref,
            "is_diff": False}


# ---------------------------------------------------------------------------
# Numpy fallback (projected gradient on a quadratic with box + smoothness)
# ---------------------------------------------------------------------------


def project_numpy(
    p_tilde: np.ndarray,
    p_prev: np.ndarray,
    cfg: SafetyConfig,
    incidence: np.ndarray | None = None,
    cap_kw: np.ndarray | None = None,
    nominal_load: np.ndarray | None = None,
    p_ref: np.ndarray | None = None,
    max_iter: int = 50,
    lr: float = 0.5,
) -> np.ndarray:
    """Projected-gradient solver for the box + smoothness + bus-cap problem."""
    p = p_tilde.copy()

    def project_box_and_smooth(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, p_prev - cfg.delta_smooth, p_prev + cfg.delta_smooth)
        x = np.clip(x, cfg.p_min, cfg.p_max)
        return x

    if incidence is None or cap_kw is None or nominal_load is None or p_ref is None:
        return project_box_and_smooth(p)

    # Lagrangian projected gradient
    lam = np.zeros(cap_kw.shape, dtype=np.float64)
    p_ref_safe = np.maximum(p_ref, 1e-3)
    for _ in range(max_iter):
        # gradient wrt residual
        grad_obj = 2.0 * (p - p_tilde)
        # ∂(bus_load)/∂p = -incidence * (nominal_load * elasticity / p_ref)
        sens = -incidence * (nominal_load * cfg.elasticity / p_ref_safe)[None, :]
        grad_lag = sens.T @ lam
        p = p - lr * (grad_obj + grad_lag) * 0.5
        p = project_box_and_smooth(p)

        load = nominal_load * (1.0 - cfg.elasticity * (p - p_ref) / p_ref_safe)
        bus_load = incidence @ load
        violation = np.maximum(bus_load - cap_kw, 0.0)
        lam = np.maximum(lam + 0.5 * violation, 0.0)
        if violation.max() < 1e-3:
            break
    return p


# ---------------------------------------------------------------------------
# Public dispatch
# ---------------------------------------------------------------------------


def project_prices(
    p_tilde: np.ndarray,
    p_prev: np.ndarray,
    cfg: SafetyConfig,
    *,
    incidence: np.ndarray | None = None,
    cap_kw: np.ndarray | None = None,
    nominal_load: np.ndarray | None = None,
    p_ref: np.ndarray | None = None,
) -> np.ndarray:
    """One-shot projection (numpy preferred, falls back to CVXPY if available)."""
    if _HAS_CVXPY and incidence is not None and cap_kw is not None:
        info = build_safety_layer(cfg, incidence=incidence, cap_kw=cap_kw)
        if info is None:
            return project_numpy(p_tilde, p_prev, cfg, incidence, cap_kw,
                                 nominal_load, p_ref)
        info["p_tilde"].value = p_tilde
        info["p_prev"].value = p_prev
        info["nominal_load"].value = nominal_load if nominal_load is not None else np.zeros_like(p_tilde)
        info["p_ref"].value = p_ref if p_ref is not None else p_prev
        info["problem"].solve(solver=getattr(cp, "CLARABEL", "ECOS"))
        return np.asarray(info["p"].value, dtype=np.float32)
    return project_numpy(p_tilde, p_prev, cfg, incidence, cap_kw,
                         nominal_load, p_ref).astype(np.float32)


__all__ = [
    "SafetyConfig",
    "build_safety_layer",
    "project_numpy",
    "project_prices",
]
