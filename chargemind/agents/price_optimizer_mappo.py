"""Price Optimization Agent — thin wrapper around MAPPO.

This is the public interface used by the orchestrator and training scripts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chargemind.envs.chargemind_sim import ChargeMindEnv
from chargemind.models.mappo import MAPPO, MAPPOConfig


@dataclass
class PriceOptimizerConfig(MAPPOConfig):
    pass


class PriceOptimizer:
    """Wraps a MAPPO trainer and exposes `propose_prices`."""

    def __init__(self, env: ChargeMindEnv, cfg: PriceOptimizerConfig | None = None,
                 device: str = "cpu"):
        if cfg is None:
            cfg = PriceOptimizerConfig(
                obs_dim=env.obs_dim,
                act_dim=env.act_dim,
                n_agents=env.n_agents,
                action_low=env.cfg.min_tariff,
                action_high=env.cfg.max_tariff,
            )
        self.env = env
        self.trainer = MAPPO(cfg=cfg, device=device)

    def fit(self, n_iters: int = 50, verbose: bool = True) -> list[dict]:
        return self.trainer.learn(self.env, n_iters=n_iters, verbose=verbose)

    def propose_prices(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        action, _ = self.trainer.act(obs, deterministic=deterministic)
        return action

    @property
    def actor(self):
        return self.trainer.actor

    @property
    def critic(self):
        return self.trainer.critic


__all__ = ["PriceOptimizer", "PriceOptimizerConfig"]
