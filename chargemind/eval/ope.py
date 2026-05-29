"""Off-policy evaluation utilities (FQE + Doubly-Robust + IPS).

Used to estimate the value of a candidate pricing policy *without*
deploying it, on a logged dataset of (state, action, reward, next_state).

References
----------
* Le, Voloshin & Yue (2019) "Batch Policy Learning under Constraints."
* Dudík, Langford & Li (2011) "Doubly Robust Policy Evaluation."
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LoggedDataset:
    states: np.ndarray            # (N, S)
    actions: np.ndarray           # (N, A)
    behavior_log_prob: np.ndarray # (N,)
    rewards: np.ndarray           # (N,)
    next_states: np.ndarray       # (N, S)
    dones: np.ndarray             # (N,)


def importance_sampling(
    data: LoggedDataset,
    target_log_prob_fn,
    clip_ratio: float = 10.0,
) -> dict[str, float]:
    target_log_prob = target_log_prob_fn(data.states, data.actions)
    rho = np.exp(np.clip(target_log_prob - data.behavior_log_prob, -10, 10))
    rho = np.clip(rho, 0.0, clip_ratio)
    is_value = float((rho * data.rewards).mean())
    eff_sample = float((rho.sum()) ** 2 / max((rho ** 2).sum(), 1e-9))
    return {
        "ips_value": is_value,
        "effective_sample_size": eff_sample,
        "mean_ratio": float(rho.mean()),
        "max_ratio": float(rho.max()),
    }


def fitted_q_evaluation(
    data: LoggedDataset,
    target_action_fn,
    n_iters: int = 50,
    gamma: float = 0.995,
) -> dict[str, float]:
    """Tabular FQE with a small ridge regressor on a feature mapping.

    The feature mapping here is just the concatenation of state and action
    plus the squared norm — fine for evaluation at the sandbox scale.
    """
    from sklearn.linear_model import Ridge

    def phi(s: np.ndarray, a: np.ndarray) -> np.ndarray:
        sa = np.concatenate([s, a], axis=-1)
        return np.concatenate([sa, np.linalg.norm(sa, axis=-1, keepdims=True) ** 2], axis=-1)

    Q = np.zeros(len(data.rewards), dtype=np.float64)
    for _ in range(n_iters):
        target_actions = target_action_fn(data.next_states)
        next_phi = phi(data.next_states, target_actions)
        target = data.rewards + gamma * (1 - data.dones) * (next_phi @ np.zeros(next_phi.shape[1]) + Q.mean())
        cur_phi = phi(data.states, data.actions)
        reg = Ridge(alpha=1.0)
        reg.fit(cur_phi, target)
        Q = reg.predict(cur_phi)
    return {"fqe_value": float(Q.mean())}


def doubly_robust(
    data: LoggedDataset,
    target_log_prob_fn,
    value_estimator_fn,
    clip_ratio: float = 10.0,
) -> dict[str, float]:
    target_log_prob = target_log_prob_fn(data.states, data.actions)
    rho = np.exp(np.clip(target_log_prob - data.behavior_log_prob, -10, 10))
    rho = np.clip(rho, 0.0, clip_ratio)
    v_hat = value_estimator_fn(data.states)
    dr = float((v_hat + rho * (data.rewards - v_hat)).mean())
    return {"dr_value": dr, "v_hat_mean": float(v_hat.mean())}


__all__ = ["LoggedDataset", "importance_sampling",
           "fitted_q_evaluation", "doubly_robust"]
