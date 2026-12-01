"""Stage 5 CLI: Unified Head-to-Head Benchmark across ALL 7 RecSys Algorithms (Feed & E-commerce).

Compares on the exact same held-out user sessions:
  1. Random
  2. Popularity
  3. Greedy Supervised CTR (click-only)
  4. LinUCB (Contextual Bandit — Optimism under Uncertainty)
  5. Neural Thompson Sampling (Nonlinear Contextual Bandit)
  6. Session-GRU PPO (Online Long-Term Session RL)
  7. Offline CQL (Trained purely from legacy logs — ZERO online training!)

Plus measures Two-Stage Retrieval -> RL Reranker serving latency!

Run with:
    uv run python scripts/05_compare_all.py
"""

from __future__ import annotations

import argparse

from rl_recsys.bandits import LinUCBPolicy, NeuralThompsonBandit
from rl_recsys.baselines import (
    GreedySupervisedCTRPolicy,
    PopularityPolicy,
    RandomPolicy,
    evaluate_policy,
)
from rl_recsys.env import EnvConfig, RecSysEnv
from rl_recsys.offline import CQLConfig, CQLOfflineRecPolicy, collect_logged_dataset
from rl_recsys.ppo import PPOConfig, PPORecPolicy
from rl_recsys.reranker import TwoStageRecommender


def benchmark_domain(mode: str, eval_episodes: int) -> None:
    env = RecSysEnv(EnvConfig(mode=mode, seed=42))  # type: ignore[arg-type]

    rnd = RandomPolicy(seed=1)
    pop = PopularityPolicy(env.n_items, seed=2)
    ctr = GreedySupervisedCTRPolicy(env.pair_feature_dim, lr=0.06, epsilon=0.08, seed=3)
    linucb = LinUCBPolicy(env.n_items, env.cfg.latent_dim, alpha=0.8, l2_reg=1.0, seed=4)
    nts = NeuralThompsonBandit(env.pair_feature_dim, env.n_items, hidden_dim=24, v_scale=0.35, seed=5)

    for pol in (pop, ctr, linucb, nts):
        evaluate_policy(env, pol, n_episodes=350, seed_offset=100, online_update=True, greedy=False)

    ppo = PPORecPolicy(
        env.state_dim,
        env.pair_feature_dim,
        env.n_items,
        cfg=PPOConfig(total_updates=45, episodes_per_update=16, seed=42),
    )
    ppo.train_on_env(env, total_updates=45, verbose=False)

    logs = collect_logged_dataset(
        env, ctr, n_episodes=350, seed_offset=20_000, epsilon_floor=0.25, seed=42
    )
    cql = CQLOfflineRecPolicy(
        env.pair_feature_dim, env.n_items, cfg=CQLConfig(epochs=18, cql_alpha=0.25, seed=42)
    )
    cql.train_offline(logs, verbose=False)

    print(f"\n================ FULL BENCHMARK: mode={mode!r} ({eval_episodes} held-out sessions) ================")
    header = (
        f"{'Algorithm':<16s} | {'Paradigm':<18s} | {'Return':>7s} | {'Len':>5s} | "
        f"{'CTR':>5s} | {'Conv':>5s} | {'Trap%':>6s} | {'Div':>4s}"
    )
    print(header)
    print("-" * len(header))

    rows = [
        (rnd, "Lower Bound"),
        (pop, "Heuristic"),
        (ctr, "Supervised CTR"),
        (linucb, "Linear Bandit"),
        (nts, "Neural Bandit"),
        (ppo, "Online Session RL"),
        (cql, "Offline RL (CQL)"),
    ]
    for pol, paradigm in rows:
        m = evaluate_policy(env, pol, n_episodes=eval_episodes, seed_offset=10_000, greedy=True)
        print(
            f"{m.policy_name:<16s} | {paradigm:<18s} | {m.mean_return:7.2f} | "
            f"{m.mean_session_len:5.1f} | {m.ctr:5.2f} | {m.conversion_rate:5.2f} | "
            f"{100*m.trap_rate:5.1f}% | {m.category_diversity:4.2f}"
        )

    # Measure Two-Stage Retrieval -> RL Reranker latency
    obs = env.reset(seed=999)
    for pol in (linucb, ppo, cql):
        rec = TwoStageRecommender(env, pol, retrieval_k=12, exploration_slots=2)
        res = rec.recommend(obs, top_m=5)
        top_ids = [item.item_id for item in res.ranked_slate]
        print(f"  [Two-Stage API] {pol.name:<12s} | K=12 -> Top-5={top_ids} | {res.latency_ms:.2f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Head-to-head benchmark of all 7 RL RecSys methods.")
    parser.add_argument("--mode", choices=["feed", "ecommerce", "both"], default="both")
    parser.add_argument("--eval-episodes", type=int, default=200)
    args = parser.parse_args()

    modes = ["feed", "ecommerce"] if args.mode == "both" else [args.mode]
    for mode in modes:
        benchmark_domain(mode, args.eval_episodes)


if __name__ == "__main__":
    main()
