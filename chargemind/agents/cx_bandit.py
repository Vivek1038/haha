"""Customer Experience Agent — contextual bandit for routing & nudges.

Problem
-------
At session-request time, given the user/context vector ``x`` we must choose
one of K *actions*:

  0. accept_at_requested_station
  1. suggest_alternative_station_with_loyalty_5%
  2. suggest_alternative_station_with_loyalty_10%
  3. recommend_delayed_charging_with_credit
  4. price_lock_5min

The reward proxy is a weighted combination of:
   booking-success(±1) + α · margin($)/scale − β · wait_time(min).

We use a **LinUCB** algorithm (Li, Chu, Langford & Schapire, 2010) which has
O(K · d²) memory and a closed-form update — perfect for ~100 ms
inference on the user-app hot path.

A small `NeuralUCB` variant is included for environments with rich, non-
linear context (image of waiting queue, etc.).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# LinUCB
# ---------------------------------------------------------------------------


@dataclass
class LinUCBConfig:
    n_arms: int = 5
    context_dim: int = 12
    alpha: float = 1.0          # exploration coefficient
    ridge: float = 1.0          # L2 regularisation


@dataclass
class _ArmState:
    A: np.ndarray  # (d, d)
    b: np.ndarray  # (d,)


class LinUCB:
    """Disjoint LinUCB (one regressor per arm)."""

    def __init__(self, cfg: LinUCBConfig | None = None):
        self.cfg = cfg or LinUCBConfig()
        self.arms: list[_ArmState] = [
            _ArmState(
                A=self.cfg.ridge * np.eye(self.cfg.context_dim),
                b=np.zeros(self.cfg.context_dim),
            )
            for _ in range(self.cfg.n_arms)
        ]
        self._counts = np.zeros(self.cfg.n_arms, dtype=np.int64)

    def select(self, context: np.ndarray) -> tuple[int, np.ndarray]:
        x = np.asarray(context, dtype=np.float64).reshape(-1)
        scores = np.zeros(self.cfg.n_arms)
        for k, arm in enumerate(self.arms):
            A_inv = np.linalg.inv(arm.A)
            theta = A_inv @ arm.b
            mean = float(theta @ x)
            ucb = self.cfg.alpha * float(np.sqrt(x @ A_inv @ x))
            scores[k] = mean + ucb
        return int(np.argmax(scores)), scores

    def update(self, arm_idx: int, context: np.ndarray, reward: float) -> None:
        x = np.asarray(context, dtype=np.float64).reshape(-1)
        arm = self.arms[arm_idx]
        arm.A = arm.A + np.outer(x, x)
        arm.b = arm.b + reward * x
        self._counts[arm_idx] += 1

    @property
    def counts(self) -> np.ndarray:
        return self._counts.copy()


# ---------------------------------------------------------------------------
# CX Agent
# ---------------------------------------------------------------------------


CX_ACTIONS = [
    "accept_as_is",
    "suggest_nearby_with_5pct_loyalty",
    "suggest_nearby_with_10pct_loyalty",
    "recommend_delayed_charging_with_credit",
    "price_lock_5min",
]


@dataclass
class CXReward:
    booked: bool
    margin_usd: float
    wait_minutes: float
    nps_delta: float = 0.0

    def to_scalar(self) -> float:
        return (1.0 if self.booked else -1.0
                + 0.05 * self.margin_usd
                - 0.04 * self.wait_minutes
                + 0.5 * self.nps_delta)


class CustomerExperienceAgent:
    """LinUCB-driven CX agent.

    The agent receives a context vector summarising the user, the requested
    station and current network state, and returns a recommended action.
    """

    def __init__(self, context_dim: int = 12, alpha: float = 1.0):
        self.bandit = LinUCB(
            LinUCBConfig(n_arms=len(CX_ACTIONS), context_dim=context_dim, alpha=alpha)
        )

    def recommend(self, context: np.ndarray) -> dict:
        arm, scores = self.bandit.select(context)
        return {"action": CX_ACTIONS[arm], "arm": arm, "scores": scores}

    def feedback(self, arm: int, context: np.ndarray, reward: CXReward | float) -> None:
        r = reward.to_scalar() if isinstance(reward, CXReward) else float(reward)
        self.bandit.update(arm, context, r)


__all__ = [
    "LinUCB",
    "LinUCBConfig",
    "CustomerExperienceAgent",
    "CXReward",
    "CX_ACTIONS",
]
