"""Smoke tests for the LinUCB CX bandit."""
import numpy as np

from chargemind.agents.cx_bandit import (
    CX_ACTIONS, CXReward, CustomerExperienceAgent, LinUCB, LinUCBConfig,
)


def test_linucb_select_returns_valid_arm():
    bandit = LinUCB(LinUCBConfig(n_arms=3, context_dim=5))
    arm, scores = bandit.select(np.ones(5))
    assert 0 <= arm < 3
    assert scores.shape == (3,)


def test_linucb_update_changes_counts():
    bandit = LinUCB(LinUCBConfig(n_arms=3, context_dim=5))
    bandit.update(1, np.ones(5), 1.0)
    assert bandit.counts[1] == 1
    assert bandit.counts.sum() == 1


def test_cx_agent_recommend_action_in_set():
    cx = CustomerExperienceAgent(context_dim=4, alpha=1.0)
    rec = cx.recommend(np.zeros(4))
    assert rec["action"] in CX_ACTIONS
    cx.feedback(rec["arm"], np.zeros(4),
                CXReward(booked=True, margin_usd=2.0, wait_minutes=3.0))


def test_linucb_learns_simple_signal():
    """If arm 0 always gives high reward and arm 1 always gives 0, after enough
    plays the bandit should pick arm 0 most of the time."""
    rng = np.random.default_rng(0)
    bandit = LinUCB(LinUCBConfig(n_arms=2, context_dim=3, alpha=0.5))
    for _ in range(200):
        ctx = rng.normal(size=3)
        a, _ = bandit.select(ctx)
        r = 1.0 if a == 0 else 0.0
        bandit.update(a, ctx, r)
    counts = bandit.counts
    assert counts[0] > counts[1]
