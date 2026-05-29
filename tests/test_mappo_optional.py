"""Optional smoke tests for MAPPO — skipped if torch isn't installed."""
import importlib.util

import numpy as np
import pytest

torch_installed = importlib.util.find_spec("torch") is not None


@pytest.mark.skipif(not torch_installed, reason="torch not installed")
def test_mappo_one_iter():
    from chargemind.agents.price_optimizer_mappo import (
        PriceOptimizer, PriceOptimizerConfig,
    )
    from chargemind.envs.chargemind_sim import ChargeMindEnv, EnvConfig

    env = ChargeMindEnv(EnvConfig(n_stations=4, horizon_steps=16, seed=0))
    cfg = PriceOptimizerConfig(
        obs_dim=env.obs_dim, act_dim=1, n_agents=4,
        hidden=16, critic_hidden=32,
        rollout_len=8, n_epochs=1, minibatches=2,
        action_low=env.cfg.min_tariff, action_high=env.cfg.max_tariff,
    )
    opt = PriceOptimizer(env, cfg=cfg)
    history = opt.fit(n_iters=1, verbose=False)
    assert len(history) == 1
    obs, _ = env.reset()
    a = opt.propose_prices(obs, deterministic=True)
    assert a.shape == (4,)
    assert np.all(a >= env.cfg.min_tariff - 1e-3)
    assert np.all(a <= env.cfg.max_tariff + 1e-3)


@pytest.mark.skipif(not torch_installed, reason="torch not installed")
def test_tft_forward():
    import torch

    from chargemind.models.tft import TFT, TFTConfig, quantile_loss

    cfg = TFTConfig(
        n_past_features=3, n_future_features=2, n_static_features=2,
        history_len=8, horizon=4, hidden=8, n_heads=2,
    )
    model = TFT(cfg)
    past = torch.randn(2, 8, 3)
    fut = torch.randn(2, 4, 2)
    stat = torch.randn(2, 2)
    pred, info = model(past, fut, stat)
    assert pred.shape == (2, 4, len(cfg.quantiles))
    target = torch.randn(2, 4)
    loss = quantile_loss(pred, target, cfg.quantiles)
    assert torch.isfinite(loss)
