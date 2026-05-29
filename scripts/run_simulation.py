#!/usr/bin/env python
"""Run scenario simulations comparing ChargeMind vs. baselines.

  # Random pricing baseline
  python scripts/run_simulation.py --policy random --episodes 5

  # Time-of-Use baseline
  python scripts/run_simulation.py --policy tou --episodes 5

  # Trained MAPPO checkpoint
  python scripts/run_simulation.py --policy mappo --checkpoint checkpoints/mappo.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rich.console import Console
from rich.table import Table

from chargemind.agents.price_optimizer_mappo import PriceOptimizer, PriceOptimizerConfig
from chargemind.envs.chargemind_sim import ChargeMindEnv, EnvConfig
from chargemind.eval.metrics import grid_metrics
from chargemind.utils.seed import set_seed

console = Console()


# ---------------------------------------------------------------------------
# Baseline policies
# ---------------------------------------------------------------------------


def policy_flat(_obs, _t, env: ChargeMindEnv):
    return np.full(env.n_agents, env.cfg.base_tariff, dtype=np.float32)


def policy_tou(_obs, t, env: ChargeMindEnv):
    hour = (t * 0.25) % 24
    if 17 <= hour < 22:
        return np.full(env.n_agents, 0.45, dtype=np.float32)
    if 0 <= hour < 6:
        return np.full(env.n_agents, 0.18, dtype=np.float32)
    return np.full(env.n_agents, 0.28, dtype=np.float32)


def policy_random(_obs, _t, env: ChargeMindEnv):
    return np.random.uniform(env.cfg.min_tariff, env.cfg.max_tariff, env.n_agents).astype(np.float32)


def policy_lmp_passthrough(obs, _t, env: ChargeMindEnv):
    # obs col 4 = lmp (USD/kWh); add a 30% margin
    lmp = obs[:, 4]
    return np.clip(lmp + 0.10, env.cfg.min_tariff, env.cfg.max_tariff).astype(np.float32)


def make_mappo_policy(env: ChargeMindEnv, checkpoint: str):
    state = torch.load(checkpoint, map_location="cpu")
    cfg = PriceOptimizerConfig(**state["config"])
    opt = PriceOptimizer(env, cfg=cfg)
    opt.actor.load_state_dict(state["actor"])
    opt.critic.load_state_dict(state["critic"])

    def fn(obs, _t, _env):
        return opt.propose_prices(obs, deterministic=True)

    return fn


POLICIES = {
    "flat": policy_flat,
    "tou": policy_tou,
    "random": policy_random,
    "lmp": policy_lmp_passthrough,
}


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------


def run_episode(env: ChargeMindEnv, policy_fn) -> dict:
    obs, _ = env.reset()
    log = {"reward": [], "revenue": [], "kwh": [], "renew": [], "ratio": [], "viol": 0}
    for t in range(env.cfg.horizon_steps):
        action = policy_fn(obs, t, env)
        obs, rew, term, trunc, info = env.step(action)
        log["reward"].append(rew.sum())
        log["revenue"].append(info["revenue_total"])
        log["kwh"].append(info["kwh_total"])
        log["renew"].append(info["renewable_share"])
        log["ratio"].append(info["max_transformer_ratio"])
        log["viol"] += info["violations"]
        if term or trunc:
            break
    return log


def summarise(log: dict) -> dict:
    ratio = np.array(log["ratio"])
    rev = np.array(log["revenue"])
    kwh = np.array(log["kwh"])
    g = grid_metrics(ratio)
    return {
        "total_revenue": float(rev.sum()),
        "mean_revenue_per_step": float(rev.mean()),
        "total_kwh": float(kwh.sum()),
        "mean_renewable_share": float(np.mean(log["renew"])),
        "violations": int(log["viol"]),
        "peak_to_average_ratio": g["peak_to_average_ratio"],
        "loss_of_life_hours": g["loss_of_life_hours"],
        "max_load_ratio": float(ratio.max()),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=list(POLICIES.keys()) + ["mappo", "all"], default="random")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--num-stations", type=int, default=16)
    p.add_argument("--horizon-steps", type=int, default=96 * 7)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    env_cfg = EnvConfig(
        n_stations=args.num_stations,
        horizon_steps=args.horizon_steps,
        seed=args.seed,
    )

    if args.policy == "all":
        wanted = list(POLICIES.keys())
        if args.checkpoint:
            wanted.append("mappo")
    else:
        wanted = [args.policy]

    table = Table(title="ChargeMind scenario summary")
    table.add_column("policy", style="cyan")
    for col in ("revenue", "kWh", "renew_share", "PAR", "max_ratio", "violations"):
        table.add_column(col, justify="right")

    for policy_name in wanted:
        env = ChargeMindEnv(env_cfg)
        if policy_name == "mappo":
            if not args.checkpoint:
                console.print("[red]--checkpoint required for mappo policy[/]")
                continue
            policy_fn = make_mappo_policy(env, args.checkpoint)
        else:
            policy_fn = POLICIES[policy_name]

        summaries = [summarise(run_episode(env, policy_fn)) for _ in range(args.episodes)]
        agg = {k: float(np.mean([s[k] for s in summaries])) for k in summaries[0]}
        table.add_row(
            policy_name,
            f"{agg['total_revenue']:,.0f}",
            f"{agg['total_kwh']:,.0f}",
            f"{agg['mean_renewable_share']:.2%}",
            f"{agg['peak_to_average_ratio']:.2f}",
            f"{agg['max_load_ratio']:.2f}",
            f"{int(agg['violations'])}",
        )

    console.print(table)


if __name__ == "__main__":
    main()
