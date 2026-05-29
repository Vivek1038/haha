"""PettingZoo ParallelEnv adapter (lazy import only).

This is a tiny wrapper so that `ChargeMindEnv` can plug into Ray RLlib /
SuperSuit / Tianshou MARL pipelines without forcing a hard PettingZoo
dependency on the rest of the codebase.
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from chargemind.envs.chargemind_sim import ChargeMindEnv


class ChargeMindPZ(ParallelEnv):
    metadata = {"render_modes": ["ansi"], "name": "chargemind_v0"}

    def __init__(self, env: ChargeMindEnv):
        super().__init__()
        self.env = env
        self.possible_agents = [f"station_{i}" for i in range(env.n_agents)]
        self.agents = list(self.possible_agents)
        obs_low = -np.inf * np.ones(env.obs_dim, dtype=np.float32)
        obs_high = np.inf * np.ones(env.obs_dim, dtype=np.float32)
        act_low = np.array([env.cfg.min_tariff], dtype=np.float32)
        act_high = np.array([env.cfg.max_tariff], dtype=np.float32)
        self.observation_spaces = {
            a: spaces.Box(obs_low, obs_high, dtype=np.float32) for a in self.possible_agents
        }
        self.action_spaces = {
            a: spaces.Box(act_low, act_high, dtype=np.float32) for a in self.possible_agents
        }

    def reset(self, seed=None, options=None):
        obs, _ = self.env.reset(seed=seed)
        self.agents = list(self.possible_agents)
        return {a: obs[i] for i, a in enumerate(self.agents)}, {a: {} for a in self.agents}

    def step(self, actions):
        a_arr = np.array([float(actions[a]) for a in self.possible_agents], dtype=np.float32)
        obs, reward, term, trunc, info = self.env.step(a_arr)
        out_obs = {a: obs[i] for i, a in enumerate(self.possible_agents)}
        out_rew = {a: float(reward[i]) for i, a in enumerate(self.possible_agents)}
        out_term = {a: term for a in self.possible_agents}
        out_trunc = {a: trunc for a in self.possible_agents}
        if term or trunc:
            self.agents = []
        return out_obs, out_rew, out_term, out_trunc, {a: info for a in self.possible_agents}

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]
