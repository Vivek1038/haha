"""Linearised DistFlow ("LinDistFlow") grid model.

A radial distribution feeder is described by:

  * `topology`   : list of (parent_idx, child_idx, r_pu, x_pu) edges
  * `n_buses`    : total number of buses (root has index 0)
  * `s_base_kva` : base apparent power for per-unit conversion
  * `v_base_kv`  : base voltage

We follow Baran & Wu (1989) in linearised form (LinDistFlow):

  P_{ij} = P_j + sum_{k in children(j)} P_{jk}
  V_i^2 - V_j^2 ≈ 2 (r_ij P_ij + x_ij Q_ij)

For ChargeMind we reuse only the *load aggregation* part: each station
maps to a leaf bus, the loading on each upstream feeder is the sum of
station loads on its sub-tree, and we cap it by the transformer rating.

This file ships a tiny synthetic radial topology builder so the rest of
the stack is testable without a real grid case (e.g. IEEE 33-bus).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FeederTopology:
    n_buses: int
    parent: np.ndarray            # (n_buses,) parent bus index, -1 for root
    r_pu: np.ndarray              # (n_buses,) edge resistance to parent
    x_pu: np.ndarray              # (n_buses,) edge reactance to parent
    station_to_bus: np.ndarray    # (n_stations,) bus index per station
    transformer_kva: np.ndarray   # (n_buses,) transformer rating; 0 if none
    v_nominal: float = 1.0

    @property
    def edges(self) -> list[tuple[int, int]]:
        return [(int(self.parent[b]), b) for b in range(1, self.n_buses)]

    def downstream_loads(self, station_loads_kw: np.ndarray) -> np.ndarray:
        """Aggregate station loads upstream — returns kW per bus."""
        bus_load = np.zeros(self.n_buses, dtype=np.float64)
        np.add.at(bus_load, self.station_to_bus, station_loads_kw.astype(np.float64))
        # propagate up to root
        agg = bus_load.copy()
        order = np.argsort(-self._depth())  # leaves first
        for b in order:
            p = int(self.parent[b])
            if p >= 0:
                agg[p] += agg[b]
        return agg

    def _depth(self) -> np.ndarray:
        d = np.zeros(self.n_buses, dtype=np.int32)
        for b in range(1, self.n_buses):
            d[b] = d[self.parent[b]] + 1
        return d


def make_synthetic_radial(
    n_stations: int,
    branching: int = 4,
    seed: int = 0,
) -> FeederTopology:
    """Build a tree-like radial network with ~n_stations leaves."""
    rng = np.random.default_rng(seed)

    # build a branching tree until we have enough leaves
    parent: list[int] = [-1]
    leaves: list[int] = [0]
    while len(leaves) < n_stations:
        new_leaves: list[int] = []
        for leaf in leaves:
            for _ in range(branching):
                parent.append(leaf)
                new_leaves.append(len(parent) - 1)
                if len(new_leaves) + (len(leaves) - 1 - leaves.index(leaf)) >= n_stations:
                    break
            if len(new_leaves) >= n_stations:
                break
        leaves = new_leaves

    n_buses = len(parent)
    parent_arr = np.array(parent, dtype=np.int32)

    r_pu = np.zeros(n_buses)
    x_pu = np.zeros(n_buses)
    r_pu[1:] = rng.uniform(0.02, 0.10, size=n_buses - 1)
    x_pu[1:] = rng.uniform(0.05, 0.20, size=n_buses - 1)

    leaves = leaves[:n_stations]
    station_to_bus = np.array(leaves, dtype=np.int32)

    # transformer rating ~ aggregate of subtree station capacity (rough)
    transformer_kva = np.zeros(n_buses)
    transformer_kva[0] = 30_000.0   # substation
    # primary feeders just below root get ~ split
    primary = [b for b in range(1, n_buses) if parent_arr[b] == 0]
    for b in primary:
        transformer_kva[b] = 30_000.0 / max(len(primary), 1)
    # leaves: typical pad-mount transformer rating
    for s_bus in leaves:
        if transformer_kva[s_bus] == 0:
            transformer_kva[s_bus] = float(rng.choice([250, 500, 750, 1500, 3500]))

    return FeederTopology(
        n_buses=n_buses,
        parent=parent_arr,
        r_pu=r_pu,
        x_pu=x_pu,
        station_to_bus=station_to_bus,
        transformer_kva=transformer_kva,
    )


__all__ = ["FeederTopology", "make_synthetic_radial"]
