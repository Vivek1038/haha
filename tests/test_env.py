"""Smoke tests for the ChargeMind simulator."""
import numpy as np

from chargemind.envs.chargemind_sim import ChargeMindEnv, EnvConfig
from chargemind.envs.distflow import make_synthetic_radial


def test_reset_returns_correct_shape():
    env = ChargeMindEnv(EnvConfig(n_stations=4, horizon_steps=8, seed=0))
    obs, info = env.reset()
    assert obs.shape == (4, env.obs_dim)
    assert isinstance(info, dict)


def test_step_advances_clock_and_returns_rewards():
    env = ChargeMindEnv(EnvConfig(n_stations=4, horizon_steps=4, seed=0))
    obs, _ = env.reset()
    action = np.full(4, env.cfg.base_tariff, dtype=np.float32)
    rewards = []
    for t in range(4):
        obs, r, term, trunc, info = env.step(action)
        rewards.append(r)
        assert obs.shape == (4, env.obs_dim)
        assert r.shape == (4,)
        assert info["step"] == t + 1
    assert trunc, "truncated must be True after horizon_steps"


def test_smoothness_clamp_enforced():
    env = ChargeMindEnv(EnvConfig(
        n_stations=2, horizon_steps=2, max_price_step=0.05, seed=0
    ))
    env.reset()
    # ask for a huge jump: env should clamp to max_price_step
    big_jump = np.array([10.0, 10.0], dtype=np.float32)
    env.step(big_jump)
    delta = (env.prev_prices - env.cfg.base_tariff).max()
    assert delta <= env.cfg.max_price_step + 1e-6


def test_topology_load_aggregation_consistency():
    topo = make_synthetic_radial(n_stations=8, seed=0)
    station_loads = np.full(len(topo.station_to_bus), 100.0)
    bus_loads = topo.downstream_loads(station_loads)
    # root must equal the total
    assert np.isclose(bus_loads[0], station_loads.sum())
    # every bus load >= sum of its station leaves
    for s, b in enumerate(topo.station_to_bus):
        assert bus_loads[b] >= 100.0 - 1e-6
