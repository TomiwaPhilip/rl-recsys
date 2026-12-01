"""Stage 4 CLI: Train Offline RL (CQL) strictly from historical logs + validate via OPE (IPS / DR).

Run with:
    uv run python scripts/04_offline_rl_and_ope.py
"""

from __future__ import annotations

import argparse

from rl_recsys.baselines import GreedySupervisedCTRPolicy, RandomPolicy, evaluate_policy
from rl_recsys.env import EnvConfig, RecSysEnv
from rl_recsys.offline import (
    CQLConfig,
    CQLOfflineRecPolicy,
    collect_logged_dataset,
    evaluate_policy_off_policy,
    fit_reward_model,
)


def run_mode(mode: str, log_episodes: int, eval_episodes: int) -> None:
    env = RecSysEnv(EnvConfig(mode=mode, seed=42))  # type: ignore[arg-type]

    # 1. Build a flawed legacy "production" logging policy (Supervised CTR with 25% exploration bucket)
    legacy_pol = GreedySupervisedCTRPolicy(env.pair_feature_dim, lr=0.06, epsilon=0.10, seed=1)
    evaluate_policy(env, legacy_pol, n_episodes=150, seed_offset=100, online_update=True, greedy=False)

    print(f"\n=== Stage 4 Offline RL (CQL) & Off-Policy Evaluation: mode={mode!r} ===")
    logs = collect_logged_dataset(
        env, legacy_pol, n_episodes=log_episodes, seed_offset=20_000, epsilon_floor=0.25, seed=42
    )
    print(f"Collected {len(logs):,} historical logged steps from legacy SupervisedCTR policy.")

    # 2. Train Conservative Q-Learning (CQL) STRICTLY offline from `logs` (ZERO online env calls!)
    cql = CQLOfflineRecPolicy(
        env.pair_feature_dim, env.n_items, cfg=CQLConfig(epochs=18, cql_alpha=0.25, seed=42)
    )
    cql.train_offline(logs, verbose=True)

    # 3. Off-Policy Evaluation (predict performance strictly from `logs` BEFORE deploying!)
    reward_model = fit_reward_model(logs, env.pair_feature_dim, env.n_items, epochs=12, seed=42)
    print("\n--- Off-Policy Evaluation (Predicted Per-Step Reward Strictly From Logs) ---")
    print(
        f"{'Policy':<16s} | {'DM':>7s} | {'IPS':>7s} | {'ClipIPS':>7s} | "
        f"{'DoublyR':>7s} | {'ESS':>7s} | {'TrueStepR':>9s} | {'TrueRet':>7s}"
    )
    print("-" * 86)

    for pol in (RandomPolicy(seed=0), legacy_pol, cql):
        ope = evaluate_policy_off_policy(logs, pol, env, reward_model=reward_model, clip_max=10.0)
        # Compare OPE prediction against ground-truth online simulation
        live = evaluate_policy(env, pol, n_episodes=eval_episodes, seed_offset=10_000, greedy=False)
        true_step_r = live.mean_return / max(1e-6, live.mean_session_len)
        print(
            f"{pol.name:<16s} | {ope.dm_estimate:7.3f} | {ope.ips_estimate:7.3f} | "
            f"{ope.clipped_ips_estimate:7.3f} | {ope.dr_estimate:7.3f} | "
            f"{ope.effective_sample_size:7.1f} | {true_step_r:9.3f} | {live.mean_return:7.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Offline CQL & Off-Policy Evaluation.")
    parser.add_argument("--mode", choices=["feed", "ecommerce", "both"], default="both")
    parser.add_argument("--log-episodes", type=int, default=350)
    parser.add_argument("--eval-episodes", type=int, default=150)
    args = parser.parse_args()

    modes = ["feed", "ecommerce"] if args.mode == "both" else [args.mode]
    for mode in modes:
        run_mode(mode, args.log_episodes, args.eval_episodes)


if __name__ == "__main__":
    main()
