"""Stage 3 CLI: Train Session-GRU PPO and compare against LinUCB & SupervisedCTR.

Run with:
    uv run python scripts/03_train_ppo.py
"""

from __future__ import annotations

import argparse

from rl_recsys.bandits import LinUCBPolicy
from rl_recsys.baselines import GreedySupervisedCTRPolicy, evaluate_policy
from rl_recsys.env import EnvConfig, RecSysEnv
from rl_recsys.ppo import PPOConfig, PPORecPolicy


def run_mode(mode: str, updates: int, eval_episodes: int) -> None:
    env = RecSysEnv(EnvConfig(mode=mode, seed=42))  # type: ignore[arg-type]

    print(f"\n=== Stage 3 Long-Term Session RL (PPO): mode={mode!r} ===")
    ppo = PPORecPolicy(
        state_dim=env.state_dim,
        pair_feature_dim=env.pair_feature_dim,
        n_items=env.n_items,
        cfg=PPOConfig(total_updates=updates, episodes_per_update=16, seed=42),
    )
    ppo.train_on_env(env, total_updates=updates, verbose=True)

    # Compare on the exact same held-out user sessions
    ctr_pol = GreedySupervisedCTRPolicy(env.pair_feature_dim, lr=0.06, epsilon=0.08, seed=1)
    linucb = LinUCBPolicy(env.n_items, env.cfg.latent_dim, alpha=0.8, l2_reg=1.0, seed=2)
    for pol in (ctr_pol, linucb):
        evaluate_policy(env, pol, n_episodes=350, seed_offset=100, online_update=True, greedy=False)

    print(f"\nHeld-out Evaluation ({eval_episodes} sessions, mode={mode!r}):")
    header = (
        f"{'Policy':<16s} | {'Return':>7s} | {'Len':>5s} | {'CTR':>5s} | "
        f"{'Conv':>5s} | {'Trap%':>6s} | {'Div(C)':>6s}"
    )
    print(header)
    print("-" * len(header))
    for pol in (ctr_pol, linucb, ppo):
        m = evaluate_policy(env, pol, n_episodes=eval_episodes, seed_offset=10_000, greedy=True)
        print(
            f"{m.policy_name:<16s} | {m.mean_return:7.2f} | {m.mean_session_len:5.1f} | "
            f"{m.ctr:5.2f} | {m.conversion_rate:5.2f} | {100*m.trap_rate:5.1f}% | "
            f"{m.category_diversity:6.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Session-GRU PPO on RecSysEnv.")
    parser.add_argument("--mode", choices=["feed", "ecommerce", "both"], default="both")
    parser.add_argument("--updates", type=int, default=45)
    parser.add_argument("--eval-episodes", type=int, default=200)
    args = parser.parse_args()

    modes = ["feed", "ecommerce"] if args.mode == "both" else [args.mode]
    for mode in modes:
        run_mode(mode, args.updates, args.eval_episodes)


if __name__ == "__main__":
    main()
