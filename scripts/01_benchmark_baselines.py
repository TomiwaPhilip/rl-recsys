"""Stage 1 CLI: Benchmark classic RecSys baselines across Feed & E-commerce modes.

Run with:
    uv run python scripts/01_benchmark_baselines.py
"""

from __future__ import annotations

import argparse

from rl_recsys.baselines import (
    GreedySupervisedCTRPolicy,
    PopularityPolicy,
    RandomPolicy,
    evaluate_policy,
)
from rl_recsys.env import EnvConfig, RecSysEnv


def run_mode(mode: str, train_episodes: int, eval_episodes: int) -> None:
    env = RecSysEnv(EnvConfig(mode=mode, seed=42))  # type: ignore[arg-type]
    policies = [
        RandomPolicy(seed=1),
        PopularityPolicy(env.n_items, seed=2),
        GreedySupervisedCTRPolicy(env.pair_feature_dim, lr=0.06, epsilon=0.08, seed=3),
    ]

    print(f"\n=== Stage 1 Baselines: mode={mode!r} (train={train_episodes}, eval={eval_episodes}) ===")
    header = (
        f"{'Policy':<16s} | {'Return':>7s} | {'Len':>5s} | {'CTR':>5s} | "
        f"{'Conv':>5s} | {'Trap%':>6s} | {'Div(C)':>6s}"
    )
    print(header)
    print("-" * len(header))

    for pol in policies:
        if pol.name != "random":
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark RecSys baselines on feed and ecommerce.")
    parser.add_argument("--mode", choices=["feed", "ecommerce", "both"], default="both")
    parser.add_argument("--train-episodes", type=int, default=300)
    parser.add_argument("--eval-episodes", type=int, default=200)
    args = parser.parse_args()

    modes = ["feed", "ecommerce"] if args.mode == "both" else [args.mode]
    for mode in modes:
        run_mode(mode, args.train_episodes, args.eval_episodes)


if __name__ == "__main__":
    main()
