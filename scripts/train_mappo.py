#!/usr/bin/env python
"""Train the MAPPO pricing policy in the ChargeMind simulator.

  python scripts/train_mappo.py --episodes 50 --num-stations 16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rich.console import Console

from chargemind.agents.price_optimizer_mappo import PriceOptimizer, PriceOptimizerConfig
from chargemind.envs.chargemind_sim import ChargeMindEnv, EnvConfig
from chargemind.eval.metrics import grid_metrics, pricing_metrics, user_metrics
from chargemind.utils.seed import set_seed

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=50, help="MAPPO training iterations")
    p.add_argument("--num-stations", type=int, default=16)
    p.add_argument("--rollout-len", type=int, default=96)
    p.add_argument("--horizon-steps", type=int, default=96 * 7)
    p.add_argument("--lr-actor", type=float, default=3e-4)
    p.add_argument("--lr-critic", type=float, default=1e-3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="checkpoints/mappo.pt")
    p.add_argument("--evaluate", action="store_true",
                   help="Run a deterministic eval episode after training")
    return p.parse_args()


def evaluate(opt: PriceOptimizer, env: ChargeMindEnv, n_episodes: int = 1) -> dict:
    log_revenue, log_kwh, log_renew, log_ratio = [], [], [], []
    log_violations = 0
    log_prices = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        for _ in range(env.cfg.horizon_steps):
            action = opt.propose_prices(obs, deterministic=True)
            obs, rew, term, trunc, info = env.step(action)
            log_revenue.append(info["revenue_total"])
            log_kwh.append(info["kwh_total"])
            log_renew.append(info["renewable_share"])
            log_ratio.append(info["max_transformer_ratio"])
            log_violations += info["violations"]
            log_prices.append(action.copy())
            if term or trunc:
                break
    arr_ratio = np.array(log_ratio)
    arr_rev = np.array(log_revenue)
    arr_kwh = np.array(log_kwh)
    grid = grid_metrics(arr_ratio)
    return {
        "mean_revenue": float(arr_rev.mean()),
        "total_revenue": float(arr_rev.sum()),
        "total_kwh": float(arr_kwh.sum()),
        "mean_renewable_share": float(np.mean(log_renew)),
        "violations": int(log_violations),
        **grid,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    env_cfg = EnvConfig(
        n_stations=args.num_stations,
        horizon_steps=args.horizon_steps,
        seed=args.seed,
    )
    env = ChargeMindEnv(env_cfg)

    opt_cfg = PriceOptimizerConfig(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        n_agents=env.n_agents,
        rollout_len=args.rollout_len,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        action_low=env.cfg.min_tariff,
        action_high=env.cfg.max_tariff,
    )
    opt = PriceOptimizer(env, cfg=opt_cfg, device=args.device)

    console.rule("[cyan]MAPPO training")
    history = opt.fit(n_iters=args.episodes, verbose=True)

    if args.evaluate:
        console.rule("[cyan]Deterministic evaluation")
        eval_metrics = evaluate(opt, env)
        console.log(f"eval metrics: {json.dumps(eval_metrics, indent=2)}")
    else:
        eval_metrics = None

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "actor": opt.actor.state_dict(),
            "critic": opt.critic.state_dict(),
            "config": opt_cfg.__dict__,
            "history": history,
            "eval_metrics": eval_metrics,
        },
        out,
    )
    console.log(f"saved checkpoint to {out}")


if __name__ == "__main__":
    main()
