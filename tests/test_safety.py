"""Smoke tests for the safety projection layer (numpy fallback path)."""
import numpy as np

from chargemind.envs.distflow import make_synthetic_radial
from chargemind.agents.grid_safety_projector import (
    GridSafetyProjector, GridSafetyConfig,
)
from chargemind.safety.cvxpy_layer import SafetyConfig, project_numpy


def test_box_clip_only():
    cfg = SafetyConfig(n_stations=4, p_min=0.10, p_max=0.40, delta_smooth=10.0)
    p_tilde = np.array([0.05, 0.99, 0.20, 0.45], dtype=np.float32)
    p_prev = np.array([0.20, 0.20, 0.20, 0.20], dtype=np.float32)
    p_proj = project_numpy(p_tilde, p_prev, cfg)
    assert np.all(p_proj >= cfg.p_min - 1e-6)
    assert np.all(p_proj <= cfg.p_max + 1e-6)


def test_smoothness_box():
    cfg = SafetyConfig(n_stations=3, p_min=0.05, p_max=0.95, delta_smooth=0.05)
    p_tilde = np.array([0.50, 0.50, 0.50], dtype=np.float32)
    p_prev = np.array([0.20, 0.20, 0.20], dtype=np.float32)
    p_proj = project_numpy(p_tilde, p_prev, cfg)
    assert np.all(np.abs(p_proj - p_prev) <= cfg.delta_smooth + 1e-6)


def test_grid_projector_obeys_caps():
    topo = make_synthetic_radial(n_stations=4, seed=0)
    cfg = GridSafetyConfig(n_stations=4, p_min=0.05, p_max=0.95,
                           delta_smooth=0.20, elasticity=1.0)
    proj = GridSafetyProjector(topo, cfg)
    p_tilde = np.array([0.10, 0.10, 0.10, 0.10], dtype=np.float32)
    p_prev = np.array([0.30, 0.30, 0.30, 0.30], dtype=np.float32)
    nominal = np.full(4, 200.0, dtype=np.float32)
    p_star = proj.project(p_tilde, p_prev, nominal)

    # check feasibility on the linearised demand
    p_ref = np.maximum(p_prev, 1e-3)
    load = nominal * (1.0 - cfg.elasticity * (p_star - p_prev) / p_ref)
    bus_load = proj.incidence @ load
    assert np.all(bus_load <= proj.cap_kw + 1e-2)
    assert np.all(p_star >= cfg.p_min - 1e-6)
    assert np.all(p_star <= cfg.p_max + 1e-6)
