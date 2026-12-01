"""Stage 7 CLI: End-to-End Messy Production SQLite DB -> ETL -> Propensity Recovery -> Offline CQL & OPE.

Demonstrates how a real company goes from dirty event tables (written by a biased
80% Popularity + 20% Random legacy system with NO reward, NO fatigue, NO propensities,
duplicate retry rows, position bias, delayed orders, and delayed product returns)
to a profitable Offline CQL policy validated by Doubly Robust OPE!

Run with:
    uv run python scripts/07_messy_db_to_rl.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rl_recsys.baselines import PopularityPolicy, RandomPolicy, evaluate_policy
from rl_recsys.env import EnvConfig, RecSysEnv
from rl_recsys.messy_etl import (
    ETLReport,
    MessyDBStats,
    generate_messy_production_db,
    inspect_messy_db_sample_rows,
    run_messy_db_etl,
)
from rl_recsys.offline import (
    CQLConfig,
    CQLOfflineRecPolicy,
    evaluate_policy_off_policy,
    fit_reward_model,
)


def plot_messy_db_pipeline(
    etl_report: ETLReport,
    results: list[tuple[str, float, float]],
    ope_pairs: list[tuple[str, float, float]],
    out_path: Path,
) -> None:
    """Create a 3-panel visual report of the messy-DB biases and Offline RL lift."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)
    fig.suptitle(
        "Stage 7: From Messy Production SQLite Tables to Profitable Offline RL",
        fontsize=13.5,
        fontweight="bold",
    )

    # Panel 1: Observed Position Bias in raw_impressions / raw_clicks
    ax1 = axes[0]
    slots = list(etl_report.slot_ctr.keys())
    ctrs = [100.0 * etl_report.slot_ctr[s] for s in slots]
    bars1 = ax1.bar([f"Slot {s}" for s in slots], ctrs, color="#6366f1")
    ax1.set_title("1. Position Bias in Raw DB Logs", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Observed Click-Through Rate (%)")
    ax1.set_ylim(0, max(ctrs) * 1.18)
    ax1.grid(axis="y", alpha=0.3)
    for b, val in zip(bars1, ctrs, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", fontsize=9)

    # Panel 2: Live Profit & Trap % — Legacy vs CQL (Naive Clicks) vs CQL (Business Reward)
    ax2 = axes[1]
    names = [r[0] for r in results]
    profits = [r[1] for r in results]
    traps = [r[2] for r in results]
    colors = ["#94a3b8", "#64748b", "#ef4444", "#059669"]
    bars2 = ax2.bar(names, profits, color=colors[: len(names)])
    ax2.set_title("2. Trained Strictly on Messy DB (Live Eval)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Mean Session Profit ($)")
    ax2.set_ylim(0, max(profits) * 1.22)
    ax2.tick_params(axis="x", rotation=16)
    ax2.grid(axis="y", alpha=0.3)
    for b, val, trp in zip(bars2, profits, traps, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            val + max(profits) * 0.02,
            f"${val:.1f}\n({trp:.0f}% trap)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Panel 3: Doubly Robust OPE using RECOVERED propensities pi_hat_0 vs True Online Step Profit
    ax3 = axes[2]
    o_names = [o[0] for o in ope_pairs]
    o_dr = [o[1] for o in ope_pairs]
    o_true = [o[2] for o in ope_pairs]
    x = np.arange(len(o_names))
    w = 0.34
    ax3.bar(x - w / 2, o_dr, width=w, label="Doubly Robust OPE (recovered pi_0)", color="#2563eb")
    ax3.bar(x + w / 2, o_true, width=w, label="True Online Step Profit", color="#059669")
    ax3.set_title("3. OPE With Recovered Propensities", fontsize=11, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(o_names, rotation=12)
    ax3.set_ylabel("Per-Step Value")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=8.5)

    plt.tight_layout(rect=(0, 0, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 7: Messy SQLite DB -> Offline CQL & OPE.")
    parser.add_argument("--db-path", type=Path, default=Path("runs/data/messy_prod.db"))
    parser.add_argument("--chart-path", type=Path, default=Path("runs/charts/messy_db_pipeline.png"))
    parser.add_argument("--users", type=int, default=140)
    parser.add_argument("--sessions-per-user", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()

    env = RecSysEnv(EnvConfig(mode="ecommerce", seed=42))

    # 1. Generate realistic messy SQLite database from a legacy Popularity + Random system
    print("=== Step 1: Generating Messy Production SQLite DB (80% Popularity + 20% Random) ===")
    db_stats: MessyDBStats = generate_messy_production_db(
        env,
        db_path=args.db_path,
        n_users=args.users,
        sessions_per_user=args.sessions_per_user,
        seed=42,
    )
    print(json.dumps(asdict(db_stats), indent=2))
    samples = inspect_messy_db_sample_rows(args.db_path, limit=2)
    print("\nSample raw DB rows (notice: NO reward, NO fatigue, NO propensity!):")
    for tbl, rows in samples.items():
        print(f"  {tbl}: {rows[0] if rows else 'empty'}")

    # 2. Run Point-in-Time ETL twice on the EXACT same SQLite DB:
    #    (a) Naive click reward (what a lazy click-only pipeline computes)
    #    (b) Engineered business reward (delayed order margin minus delayed returns!)
    print("\n=== Step 2: Running Point-in-Time ETL + Delayed Attribution + Propensity Recovery ===")
    naive_logs, _ = run_messy_db_etl(args.db_path, env, reward_mode="naive_clicks", seed=42)
    biz_logs, etl_report = run_messy_db_etl(args.db_path, env, reward_mode="business", seed=42)
    print(json.dumps(asdict(etl_report), indent=2))

    # 3. Train two Offline CQL models STRICTLY on the cleaned messy DB (ZERO online training!)
    # Note: on heavily Popularity-skewed logs (75% impressions on top-20% items), using a lighter
    # `cql_alpha=0.03` + Inverse Propensity Weighting (`use_ipw=True`) prevents CQL from blindly
    # copying the Popularity logger's traps while staying pessimistic about truly unseen items.
    print("\n=== Step 3: Training Debiased Offline CQL Strictly From Messy SQLite DB ===")
    cql_naive = CQLOfflineRecPolicy(
        env.pair_feature_dim,
        env.n_items,
        cfg=CQLConfig(epochs=args.epochs, gamma=0.65, cql_alpha=0.03, seed=42),
    )
    cql_naive.name = "cql_naive_clicks"
    cql_naive.train_offline(naive_logs, verbose=False, use_ipw=True)

    cql_biz = CQLOfflineRecPolicy(
        env.pair_feature_dim,
        env.n_items,
        cfg=CQLConfig(epochs=args.epochs, gamma=0.65, cql_alpha=0.03, seed=42),
    )
    cql_biz.name = "cql_business"
    cql_biz.train_offline(biz_logs, verbose=True, use_ipw=True)

    # Compare against Legacy Popularity & Random on held-out live evaluation
    rnd = RandomPolicy(seed=1)
    pop = PopularityPolicy(env.n_items, seed=2)
    evaluate_policy(env, pop, n_episodes=150, seed_offset=50, online_update=True, greedy=False)

    print("\n=== Step 4: Live Evaluation + Doubly Robust OPE (Recovered Propensities) ===")
    rm = fit_reward_model(biz_logs, env.pair_feature_dim, env.n_items, epochs=12, seed=42)

    print(
        f"{'Policy':<18s} | {'Live Profit':>11s} | {'Len':>5s} | {'Trap%':>6s} | "
        f"{'DR OPE (hat_p0)':>15s} | {'TrueStepR':>9s}"
    )
    print("-" * 78)

    plot_results: list[tuple[str, float, float]] = []
    ope_pairs: list[tuple[str, float, float]] = []
    for pol in (rnd, pop, cql_naive, cql_biz):
        live_g = evaluate_policy(env, pol, n_episodes=160, seed_offset=10_000, greedy=True)
        live_s = evaluate_policy(env, pol, n_episodes=120, seed_offset=10_000, greedy=False)
        true_step_r = live_s.mean_return / max(1e-6, live_s.mean_session_len)
        ope = evaluate_policy_off_policy(biz_logs, pol, env, reward_model=rm, clip_max=8.0)

        print(
            f"{pol.name:<18s} | ${live_g.mean_return:10.2f} | {live_g.mean_session_len:5.1f} | "
            f"{100*live_g.trap_rate:5.1f}% | {ope.dr_estimate:15.3f} | {true_step_r:9.3f}"
        )
        plot_results.append((pol.name, live_g.mean_return, 100.0 * live_g.trap_rate))
        if pol.name in ("random", "cql_naive_clicks", "cql_business"):
            ope_pairs.append((pol.name, ope.dr_estimate, round(true_step_r, 3)))

    plot_messy_db_pipeline(etl_report, plot_results, ope_pairs, args.chart_path)
    print(f"\nSaved messy SQLite DB -> {args.db_path}")
    print(f"Saved Stage 7 chart   -> {args.chart_path}")


if __name__ == "__main__":
    main()
