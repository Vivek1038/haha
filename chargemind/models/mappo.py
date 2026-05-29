"""Multi-Agent PPO with centralised critic & decentralised LSTM actors.

Implements the algorithm of:

  Yu, Velu, Vinitsky, Wang, Bayen & Wu (2022) — "The Surprising
  Effectiveness of PPO in Cooperative Multi-Agent Games" (MAPPO).

Design choices for ChargeMind:

* Continuous-action Gaussian policy (price proposal in $/kWh).
* Shared actor parameters across stations (we treat stations as homogeneous;
  station identity enters via observation features).
* Centralised critic that sees concatenated observations of all stations
  plus a global summary (CTDE).
* Optional differentiable safety-projection head — see
  `chargemind.safety.cvxpy_layer` — appended on the actor mean before
  sampling.

Kept lightweight; depends only on PyTorch.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------


def _mlp(sizes: list[int], activation=nn.Tanh, last_activation=None) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    if last_activation is not None:
        layers.append(last_activation())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Shared per-agent recurrent actor."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64):
        super().__init__()
        self.encoder = _mlp([obs_dim, hidden, hidden])
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.mean_head = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim) - 0.5)

    def forward(self, obs: torch.Tensor, h=None) -> tuple[torch.Tensor, torch.Tensor, tuple]:
        # obs: (B, T, obs_dim) or (B, obs_dim)
        if obs.dim() == 2:
            obs = obs.unsqueeze(1)
        z = self.encoder(obs)
        z, h = self.lstm(z, h)
        mean = self.mean_head(z)
        std = self.log_std.exp().expand_as(mean)
        return mean, std, h


class CentralCritic(nn.Module):
    """Critic conditioned on all agents' observations (CTDE)."""

    def __init__(self, joint_obs_dim: int, hidden: int = 128):
        super().__init__()
        self.net = _mlp([joint_obs_dim, hidden, hidden, 1])

    def forward(self, joint_obs: torch.Tensor) -> torch.Tensor:
        return self.net(joint_obs).squeeze(-1)


# ---------------------------------------------------------------------------
# MAPPO trainer
# ---------------------------------------------------------------------------


@dataclass
class MAPPOConfig:
    obs_dim: int = 10
    act_dim: int = 1
    n_agents: int = 16
    hidden: int = 64
    critic_hidden: int = 128
    rollout_len: int = 96
    n_epochs: int = 4
    minibatches: int = 4
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    gamma: float = 0.995
    gae_lambda: float = 0.95
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    max_grad_norm: float = 1.0
    action_low: float = 0.05
    action_high: float = 0.95


class MAPPO:
    """Self-contained MAPPO trainer using a single ChargeMindEnv."""

    def __init__(self, cfg: MAPPOConfig | None = None, device: str = "cpu"):
        self.cfg = cfg or MAPPOConfig()
        self.device = device
        self.actor = Actor(self.cfg.obs_dim, self.cfg.act_dim, self.cfg.hidden).to(device)
        self.critic = CentralCritic(
            joint_obs_dim=self.cfg.obs_dim * self.cfg.n_agents,
            hidden=self.cfg.critic_hidden,
        ).to(device)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.lr_critic)

    # ------------------------- action selection -------------------------

    def act(self, obs: np.ndarray, deterministic: bool = False) -> tuple[np.ndarray, dict]:
        """Sample action per agent. obs: (n_agents, obs_dim)."""
        cfg = self.cfg
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(1)
        # treat n_agents as the batch dim for the shared actor
        mean, std, _ = self.actor(obs_t)
        mean = mean.squeeze(1)
        std = std.squeeze(1)
        if deterministic:
            raw = mean
            log_prob = torch.zeros(raw.shape[0])
        else:
            dist = Normal(mean, std)
            raw = dist.sample()
            log_prob = dist.log_prob(raw).sum(-1)
        # squash to action range with tanh + affine
        scaled = self._scale_action(raw)
        return scaled.detach().cpu().numpy().reshape(cfg.n_agents), {
            "log_prob": log_prob.detach().cpu().numpy().reshape(cfg.n_agents),
            "mean": mean.detach().cpu().numpy().reshape(cfg.n_agents, cfg.act_dim),
            "std": std.detach().cpu().numpy().reshape(cfg.n_agents, cfg.act_dim),
            "raw": raw.detach().cpu().numpy(),
        }

    def _scale_action(self, raw: torch.Tensor) -> torch.Tensor:
        squashed = torch.tanh(raw)
        low = self.cfg.action_low
        high = self.cfg.action_high
        return low + (squashed + 1.0) * 0.5 * (high - low)

    # ------------------------- rollout buffer -------------------------

    def _collect_rollout(self, env) -> dict[str, np.ndarray]:
        cfg = self.cfg
        T = cfg.rollout_len
        N = cfg.n_agents
        obs_buf = np.zeros((T, N, cfg.obs_dim), dtype=np.float32)
        act_buf = np.zeros((T, N, cfg.act_dim), dtype=np.float32)
        raw_buf = np.zeros((T, N, cfg.act_dim), dtype=np.float32)
        rew_buf = np.zeros((T, N), dtype=np.float32)
        logp_buf = np.zeros((T, N), dtype=np.float32)
        val_buf = np.zeros((T,), dtype=np.float32)
        done_buf = np.zeros((T,), dtype=np.float32)

        obs, _ = env.reset()
        for t in range(T):
            action, info = self.act(obs)
            joint = torch.as_tensor(obs.reshape(-1), dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                value = self.critic(joint).item()
            next_obs, reward, term, trunc, _ = env.step(action)

            obs_buf[t] = obs
            act_buf[t, :, 0] = action
            raw_buf[t] = info["raw"].reshape(N, cfg.act_dim)
            rew_buf[t] = reward
            logp_buf[t] = info["log_prob"]
            val_buf[t] = value
            done_buf[t] = float(term or trunc)

            obs = next_obs
            if term or trunc:
                obs, _ = env.reset()

        with torch.no_grad():
            joint = torch.as_tensor(obs.reshape(-1), dtype=torch.float32, device=self.device).unsqueeze(0)
            last_val = self.critic(joint).item()
        return {
            "obs": obs_buf, "act": act_buf, "raw": raw_buf, "rew": rew_buf,
            "logp": logp_buf, "val": val_buf, "done": done_buf, "last_val": last_val,
        }

    # ------------------------- GAE -------------------------

    def _gae(self, batch: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        T = cfg.rollout_len
        rew = batch["rew"].sum(axis=1)        # team reward signal for the critic
        val = np.concatenate([batch["val"], [batch["last_val"]]])
        adv = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            mask = 1.0 - batch["done"][t]
            delta = rew[t] + cfg.gamma * val[t + 1] * mask - val[t]
            gae = delta + cfg.gamma * cfg.gae_lambda * mask * gae
            adv[t] = gae
        ret = adv + val[:-1]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return adv, ret

    # ------------------------- update -------------------------

    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        cfg = self.cfg
        adv, ret = self._gae(batch)
        T, N = cfg.rollout_len, cfg.n_agents

        # broadcast advantages to (T, N)
        adv_TN = np.broadcast_to(adv[:, None], (T, N)).copy()

        obs = torch.as_tensor(batch["obs"].reshape(T * N, cfg.obs_dim),
                              dtype=torch.float32, device=self.device)
        raw = torch.as_tensor(batch["raw"].reshape(T * N, cfg.act_dim),
                              dtype=torch.float32, device=self.device)
        old_logp = torch.as_tensor(batch["logp"].reshape(T * N),
                                   dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv_TN.reshape(T * N), dtype=torch.float32, device=self.device)
        joint_obs = torch.as_tensor(batch["obs"].reshape(T, N * cfg.obs_dim),
                                    dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret, dtype=torch.float32, device=self.device)

        idx_actor = np.arange(T * N)
        idx_critic = np.arange(T)
        mb_a = max(1, len(idx_actor) // cfg.minibatches)
        mb_c = max(1, len(idx_critic) // cfg.minibatches)

        actor_losses = []
        critic_losses = []
        entropies = []
        kls = []

        for _ in range(cfg.n_epochs):
            np.random.shuffle(idx_actor)
            np.random.shuffle(idx_critic)
            for s in range(0, len(idx_actor), mb_a):
                ids = idx_actor[s:s + mb_a]
                mean, std, _ = self.actor(obs[ids])
                mean = mean.squeeze(1)
                std = std.squeeze(1)
                dist = Normal(mean, std)
                logp = dist.log_prob(raw[ids]).sum(-1)
                ratio = torch.exp(logp - old_logp[ids])
                a = adv_t[ids]
                surr1 = ratio * a
                surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * a
                policy_loss = -torch.min(surr1, surr2).mean()
                ent = dist.entropy().sum(-1).mean()
                actor_loss = policy_loss - cfg.ent_coef * ent
                self.opt_actor.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                self.opt_actor.step()
                actor_losses.append(policy_loss.item())
                entropies.append(ent.item())
                with torch.no_grad():
                    kls.append((old_logp[ids] - logp).mean().item())

            for s in range(0, len(idx_critic), mb_c):
                ids = idx_critic[s:s + mb_c]
                value = self.critic(joint_obs[ids])
                vloss = F.mse_loss(value, ret_t[ids])
                self.opt_critic.zero_grad()
                (cfg.vf_coef * vloss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                self.opt_critic.step()
                critic_losses.append(vloss.item())

        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(kls)),
        }

    # ------------------------- training loop -------------------------

    def learn(self, env, n_iters: int = 50, verbose: bool = True) -> list[dict]:
        history = []
        for it in range(n_iters):
            batch = self._collect_rollout(env)
            stats = self.update(batch)
            stats["iter"] = it
            stats["mean_step_reward"] = float(batch["rew"].mean())
            stats["mean_step_revenue"] = float(batch["rew"].sum() / self.cfg.rollout_len)
            history.append(stats)
            if verbose:
                print(
                    f"iter {it:03d}  rew={stats['mean_step_reward']:+.3f}  "
                    f"actor={stats['actor_loss']:+.4f}  critic={stats['critic_loss']:.4f}  "
                    f"ent={stats['entropy']:+.3f}  kl={stats['approx_kl']:+.4f}"
                )
        return history


__all__ = ["MAPPO", "MAPPOConfig", "Actor", "CentralCritic"]
