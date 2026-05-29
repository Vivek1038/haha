"""ChargeMind-Sim — a parallel multi-agent simulation environment.

Each agent corresponds to one charging *station*. At every 15-minute step
the policy chooses a per-station tariff; the environment then:

  1. Samples arriving sessions (Poisson with calendar/weather modulation).
  2. Computes price-elastic demand realisation per station.
  3. Aggregates loads upstream via the radial feeder.
  4. Computes a per-station reward combining revenue, grid feasibility,
     renewable consumption and user satisfaction.
  5. Returns observations.

The class is deliberately written without a hard PettingZoo / Gymnasium
dependency so it can also be driven as a plain dictionary env from
notebooks. A `to_pettingzoo()` adapter is provided for `Ray RLlib`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from chargemind.envs.distflow import FeederTopology, make_synthetic_radial


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class EnvConfig:
    n_stations: int = 16
    horizon_steps: int = 96 * 7         # one week of 15-min slots
    base_arrivals_per_step: float = 1.5  # at avg-priced station
    base_tariff: float = 0.32            # USD/kWh average
    min_tariff: float = 0.05
    max_tariff: float = 0.95
    elasticity: float = 1.0              # log-log demand
    transformer_warn_ratio: float = 0.85
    transformer_hard_ratio: float = 1.00
    renewable_target: float = 0.50
    seed: int = 0
    # reward weights (alpha_1..alpha_4)
    w_revenue: float = 1.0
    w_grid: float = 0.6
    w_renewable: float = 0.4
    w_user: float = 0.3
    # smoothness penalty (C6)
    max_price_step: float = 0.10
    # renewable share series modulation
    renewable_amplitude: float = 0.55
    renewable_phase: float = 12.5     # peak hour for solar


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


@dataclass
class StepInfo:
    revenue: np.ndarray           # per-station
    energy_kwh: np.ndarray
    transformer_load_ratio: np.ndarray  # per-bus
    renewable_share: float
    wholesale_cost: float
    grid_violations: int
    user_utility: np.ndarray


class ChargeMindEnv:
    """Continental-scale-ready multi-agent EV pricing environment."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, config: EnvConfig | None = None,
                 topology: FeederTopology | None = None):
        self.cfg = config or EnvConfig()
        self.topology = topology or make_synthetic_radial(self.cfg.n_stations,
                                                          seed=self.cfg.seed)
        self.rng = np.random.default_rng(self.cfg.seed)

        self.t: int = 0
        self.prev_prices = np.full(self.cfg.n_stations, self.cfg.base_tariff,
                                   dtype=np.float32)
        self.station_capacity = self.rng.uniform(50, 250, size=self.cfg.n_stations).astype(np.float32)

        # vector of station-specific elasticity & arrival multipliers
        self.station_arrival_mult = self.rng.lognormal(0.0, 0.25, self.cfg.n_stations).astype(np.float32)
        self.station_eps = self.rng.uniform(0.4, 1.6, self.cfg.n_stations).astype(np.float32)

    # ------------------------- spaces -------------------------

    @property
    def n_agents(self) -> int:
        return self.cfg.n_stations

    @property
    def obs_dim(self) -> int:
        # [hour_sin, hour_cos, dow_sin, dow_cos, lmp, renewable_share,
        #  prev_price, station_capacity, transformer_ratio, queue_proxy]
        return 10

    @property
    def act_dim(self) -> int:
        return 1  # continuous price in [min_tariff, max_tariff]

    # ------------------------- helpers -------------------------

    def _exogenous(self) -> tuple[float, float, float, float]:
        # hour-of-day in [0,24); dow in [0,7)
        hour = (self.t * 0.25) % 24
        dow = (self.t // 96) % 7
        renew = max(0.0, self.cfg.renewable_amplitude
                    * np.exp(-0.5 * ((hour - self.cfg.renewable_phase) / 4.5) ** 2))
        renew += 0.10 + 0.05 * float(self.rng.normal())
        renew = float(np.clip(renew, 0.0, 0.95))
        # wholesale cost (USD/kWh): inverse of renewable share + diurnal
        lmp_mwh = 40 + 30 * np.sin(2 * np.pi * (hour - 18) / 24.0) + 8 * float(self.rng.normal())
        cost = max(0.02, lmp_mwh / 1000.0)
        return float(hour), float(dow), float(cost), float(renew)

    def _reset_obs(self, hour: float, dow: float, lmp: float, renew: float) -> np.ndarray:
        h_sin = np.sin(2 * np.pi * hour / 24)
        h_cos = np.cos(2 * np.pi * hour / 24)
        d_sin = np.sin(2 * np.pi * dow / 7)
        d_cos = np.cos(2 * np.pi * dow / 7)

        bus_load_ratio = np.zeros(self.cfg.n_stations, dtype=np.float32)
        queue = np.zeros(self.cfg.n_stations, dtype=np.float32)

        per_station = np.stack([
            np.full(self.cfg.n_stations, h_sin, dtype=np.float32),
            np.full(self.cfg.n_stations, h_cos, dtype=np.float32),
            np.full(self.cfg.n_stations, d_sin, dtype=np.float32),
            np.full(self.cfg.n_stations, d_cos, dtype=np.float32),
            np.full(self.cfg.n_stations, lmp, dtype=np.float32),
            np.full(self.cfg.n_stations, renew, dtype=np.float32),
            self.prev_prices,
            self.station_capacity / 250.0,
            bus_load_ratio,
            queue,
        ], axis=1)
        return per_station

    # ------------------------- API -------------------------

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.prev_prices[:] = self.cfg.base_tariff
        hour, dow, lmp, renew = self._exogenous()
        return self._reset_obs(hour, dow, lmp, renew), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, bool, dict]:
        """One simulation step.

        Parameters
        ----------
        action : (n_stations,) float array — proposed prices in $/kWh.

        Returns
        -------
        obs, reward, terminated, truncated, info
        """
        cfg = self.cfg
        action = np.asarray(action, dtype=np.float32).reshape(cfg.n_stations)
        # smoothness clamp (constraint C6) — soft via clip on diff
        action = np.clip(action,
                         self.prev_prices - cfg.max_price_step,
                         self.prev_prices + cfg.max_price_step)
        action = np.clip(action, cfg.min_tariff, cfg.max_tariff)

        hour, dow, lmp, renew = self._exogenous()

        # arrival rate ~ base * calendar mult * station mult
        cal_mult = self._calendar_multiplier(hour, dow)
        lam = cfg.base_arrivals_per_step * cal_mult * self.station_arrival_mult
        arrivals = self.rng.poisson(lam=lam).astype(np.float32)

        # price elasticity → realised energy demand at each station (kWh)
        avg_price = cfg.base_tariff
        elasticity = self.station_eps
        energy_per_arrival_nominal = 18.0  # ~kWh
        kwh = (arrivals * energy_per_arrival_nominal *
               (avg_price / np.maximum(action, 1e-3)) ** elasticity)
        kwh = np.minimum(kwh, self.station_capacity * 0.25)  # power×time cap

        # power kW used during the 15-min slot
        power_kw = kwh / 0.25

        # distribute over feeder & compute per-bus loading ratio
        bus_load_kw = self.topology.downstream_loads(power_kw)
        ratio = bus_load_kw / np.maximum(self.topology.transformer_kva, 1.0)
        station_bus = self.topology.station_to_bus
        station_ratio = ratio[station_bus]

        # if hard constraint is exceeded, demand is curtailed proportionally
        worst_bus = ratio.max()
        violations = int((ratio > cfg.transformer_hard_ratio).sum())
        if worst_bus > cfg.transformer_hard_ratio:
            scale = cfg.transformer_hard_ratio / worst_bus
            kwh *= scale
            power_kw *= scale
            ratio = ratio * scale
            station_ratio = ratio[station_bus]

        # rewards
        revenue = (action - lmp) * kwh                                # $ per station
        soft_grid_penalty = -np.maximum(0.0, station_ratio - cfg.transformer_warn_ratio) ** 2
        renew_bonus = renew * (kwh / np.maximum(kwh.sum(), 1.0))
        # logit-style satisfaction
        wait_proxy = np.clip(arrivals / 8.0, 0, 5.0)
        u_util = 1.0 / (1.0 + np.exp(2.0 * (action - cfg.base_tariff) + 0.4 * wait_proxy))

        per_step_reward = (
            cfg.w_revenue * revenue
            + cfg.w_grid * soft_grid_penalty
            + cfg.w_renewable * renew_bonus
            + cfg.w_user * u_util
        )

        # advance
        self.prev_prices = action
        self.t += 1
        terminated = False
        truncated = self.t >= cfg.horizon_steps

        next_obs = self._reset_obs(hour, dow, lmp, renew)
        # patch dynamic features
        next_obs[:, 6] = self.prev_prices
        next_obs[:, 8] = station_ratio
        next_obs[:, 9] = wait_proxy / 5.0

        info = {
            "revenue_total": float(revenue.sum()),
            "kwh_total": float(kwh.sum()),
            "renewable_share": renew,
            "wholesale_cost": lmp,
            "max_transformer_ratio": float(ratio.max()),
            "violations": violations,
            "step": self.t,
            "hour": hour,
            "dow": dow,
        }
        return next_obs, per_step_reward.astype(np.float32), terminated, truncated, info

    # ------------------------- exogenous helpers -------------------------

    @staticmethod
    def _calendar_multiplier(hour: float, dow: float) -> float:
        morning = np.exp(-0.5 * ((hour - 9) / 1.6) ** 2)
        evening = np.exp(-0.5 * ((hour - 19) / 1.8) ** 2)
        weekend = 0.85 if dow >= 5 else 1.0
        return float((0.25 + 0.9 * morning + 1.4 * evening) * weekend)

    # ------------------------- adapters -------------------------

    def to_pettingzoo(self):
        """Return a `pettingzoo.ParallelEnv` view of this simulator.

        Lazily imported to keep PettingZoo as an optional dependency.
        """
        from chargemind.envs._pettingzoo_adapter import ChargeMindPZ
        return ChargeMindPZ(self)


def make_env(**kwargs) -> ChargeMindEnv:
    return ChargeMindEnv(EnvConfig(**kwargs))


__all__ = ["ChargeMindEnv", "EnvConfig", "make_env"]
