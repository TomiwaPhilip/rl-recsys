"""Stage 2 CLI: Train & compare Contextual Bandits (LinUCB, NeuralTS) vs Baselines + Cold-Start Test.

Run with:
    uv run python scripts/02_train_bandits.py
"""

from __future__ import annotations

import argparse

import numpy as np

from rl_recsys.bandits import LinUCBPolicy, NeuralThompsonBandit
from rl_recsys.baselines import (
    GreedySupervisedCTRPolicy,
    PopularityPolicy,
    evaluate_policy,
)
from rl_recsys.env import EnvConfig, RecSysEnv


def run_benchmark(mode: str, train_episodes: int, eval_episodes: int) -> None:
    env = RecSysEnv(EnvConfig(mode=mode, seed=42))  # type: ignore[arg-type]

    policies = [
        PopularityPolicy(env.n_items, seed=1),
        GreedySupervisedCTRPolicy(env.pair_feature_dim, lr=0.06, epsilon=0.08, seed=2),
        LinUCBPolicy(env.n_items, env.cfg.latent_dim, alpha=0.8, l2_reg=1.0, seed=3),
        NeuralThompsonBandit(env.pair_feature_dim, env.n_items, hidden_dim=24, v_scale=0.35, seed=4),
    ]

    print(f"\n=== Stage 2 Contextual Bandits: mode={mode!r} ===")
    header = (
        f"{'Policy':<16s} | {'Return':>7s} | {'Len':>5s} | {'CTR':>5s} | "
        f"{'Conv':>5s} | {'Trap%':>6s} | {'Div(C)':>6s}"
    )
    print(header)
    print("-" * len(header))

    for pol in policies:
        evaluate_policy(
            env, pol, n_episodes=train_episodes, seed_offset=100, online_update=True, greedy=False
        )
        m = evaluate_policy(
            env, pol, n_episodes=eval_episodes, seed_offset=10_000, online_update=False, greedy=True
        )
        print(
            f"{m.policy_name:<16s} | {m.mean_return:7.2f} | {m.mean_session_len:5.1f} | "
            f"{m.ctr:5.2f} | {m.conversion_rate:5.2f} | {100*m.trap_rate:5.1f}% | "
            f"{m.category_diversity:6.2f}"
        )

    # Cold-Start Discovery Stress Test: inject 6 brand-new high-value items mid-deployment!
    cold_ids = [1, 7, 13, 19, 25, 31]
    env.catalog.inject_cold_start_items(cold_ids, np.random.default_rng(2026))
    print(f"\n--- Cold-Start Launch Test (6 new high-value items injected, mode={mode!r}) ---")
    for pol in policies:
        if isinstance(pol, LinUCBPolicy):
            pol.reset_items(cold_ids)
        # 80 live adaptation sessions with exploration ON
        m_live = evaluate_policy(
            env, pol, n_episodes=80, seed_offset=50_000, online_update=True, greedy=False
        )
        print(
            f"  {m_live.policy_name:<16s} -> cold_start_discovery={100*m_live.cold_start_rate:5.1f}% "
            f"| live_return={m_live.mean_return:6.2f} | trap%={100*m_live.trap_rate:4.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark Contextual Bandits.")
    parser.add_argument("--mode", choices=["feed", "ecommerce", "both"], default="both")
    parser.add_argument("--train-episodes", type=int, default=350)
    parser.add_argument("--eval-episodes", type=int, default=200)
    args = parser.parse_args()

    modes = ["feed", "ecommerce"] if args.mode == "both" else [args.mode]
    for mode in modes:
        run_benchmark(mode, args.train_episodes, args.eval_episodes)


if __name__ == "__main__":
    main()
