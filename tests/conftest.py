"""Shared pytest fixtures."""
import pytest


@pytest.fixture
def small_env():
    from chargemind.envs.chargemind_sim import ChargeMindEnv, EnvConfig

    return ChargeMindEnv(EnvConfig(n_stations=4, horizon_steps=8, seed=0))
