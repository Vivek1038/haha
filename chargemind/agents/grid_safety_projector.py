"""Grid Stability Agent — wraps the safety projection layer.

Has *veto power* over the price proposal coming from the MAPPO actor.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chargemind.envs.distflow import FeederTopology
from chargemind.safety.cvxpy_layer import (
    SafetyConfig,
    project_prices,
    project_numpy,
    build_safety_layer,
)


@dataclass
class GridSafetyConfig(SafetyConfig):
    """Inherits SafetyConfig and adds projector behaviour flags."""
    enabled: bool = True


class GridSafetyProjector:
    """Project per-station price proposals onto the feasible set."""

    def __init__(
        self,
        topology: FeederTopology,
        cfg: GridSafetyConfig | None = None,
    ):
        if cfg is None:
            cfg = GridSafetyConfig(n_stations=len(topology.station_to_bus))
        self.topology = topology
        self.cfg = cfg
        self.incidence = self._build_incidence()
        self.cap_kw = self._cap_per_bus()
        self._cvxpy_info = None
        if cfg.enabled:
            self._cvxpy_info = build_safety_layer(
                cfg, incidence=self.incidence, cap_kw=self.cap_kw
            )

    # ------------------------- helpers -------------------------

    def _build_incidence(self) -> np.ndarray:
        """Return matrix M such that M @ station_load_kw = aggregated_bus_load_kw.

        For each bus b, row b has a 1 at every station s whose path to root
        passes through b.
        """
        n_buses = self.topology.n_buses
        n_stations = len(self.topology.station_to_bus)
        M = np.zeros((n_buses, n_stations), dtype=np.float32)
        for s, bus in enumerate(self.topology.station_to_bus):
            cur = int(bus)
            while cur >= 0:
                M[cur, s] = 1.0
                cur = int(self.topology.parent[cur])
        return M

    def _cap_per_bus(self) -> np.ndarray:
        # convert kVA to kW with 0.95 power factor as a rough proxy
        kva = self.topology.transformer_kva.copy()
        cap = kva * 0.95
        # buses with no transformer rating are uncapped (very large)
        cap[cap < 1e-3] = 1e9
        return cap.astype(np.float32)

    # ------------------------- API -------------------------

    def project(
        self,
        p_tilde: np.ndarray,
        p_prev: np.ndarray,
        nominal_load_kw: np.ndarray,
    ) -> np.ndarray:
        """Project a proposed price vector onto the feasible set."""
        if not self.cfg.enabled:
            return np.asarray(p_tilde, dtype=np.float32)
        return project_prices(
            np.asarray(p_tilde, dtype=np.float32),
            np.asarray(p_prev, dtype=np.float32),
            cfg=self.cfg,
            incidence=self.incidence,
            cap_kw=self.cap_kw,
            nominal_load=np.asarray(nominal_load_kw, dtype=np.float32),
            p_ref=np.asarray(p_prev, dtype=np.float32),
        )

    def diff_layer(self):
        """Return the differentiable CvxpyLayer (or None if unavailable)."""
        if self._cvxpy_info and self._cvxpy_info.get("is_diff"):
            return self._cvxpy_info["layer"]
        return None


__all__ = ["GridSafetyProjector", "GridSafetyConfig"]
