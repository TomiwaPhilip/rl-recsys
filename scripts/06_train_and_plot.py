"""Stage 6 CLI: Full Logged Training Run + Saved Datasets, Checkpoints, and Matplotlib Graphs.

Saves everything to `runs/` so you can inspect the raw logged data, every
training step, saved weights, and visual learning curves:
  - `runs/data/logged_sessions_{mode}.jsonl`  : Historical interaction logs used for Offline CQL & OPE
  - `runs/checkpoints/{mode}/`                : Trained weights (`linucb.npz`, `neural_ts.pt`, `ppo_session.pt`, `offline_cql.pt`)
  - `runs/training_logs/`                     : Per-episode / per-update / per-epoch JSONL logs
  - `runs/charts/feed_learning_curves.png`    : Online Bandits + PPO + Offline CQL training curves (Feed)
  - `runs/charts/ecommerce_learning_curves.png`: Online Bandits + PPO + Offline CQL training curves (E-commerce)
  - `runs/charts/benchmark_comparison.png`    : All 7 algorithms side-by-side (Return & Trap %)
  - `runs/charts/ope_validation.png`          : Off-Policy Evaluation (DM/IPS/DR) vs. True Step Reward

Run with:
    uv run python scripts/06_train_and_plot.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")  # Headless rendering (works without opening GUI windows)
import matplotlib.pyplot as plt

from rl_recsys.bandits import LinUCBPolicy, NeuralThompsonBandit
from rl_recsys.baselines import (
    BasePolicy,
    EvalMetrics,
    GreedySupervisedCTRPolicy,
    PopularityPolicy,
    RandomPolicy,
    evaluate_policy,
)
from rl_recsys.env import EnvConfig, RecSysEnv
from rl_recsys.offline import (
    CQLConfig,
    CQLOfflineRecPolicy,
    LoggedTransition,
    OPEReport,
    collect_logged_dataset,
    evaluate_policy_off_policy,
    fit_reward_model,
)
from rl_recsys.ppo import PPOConfig, PPORecPolicy


def save_logged_dataset_jsonl(logs: list[LoggedTransition], env: RecSysEnv, path: Path) -> None:
    """Persist historical interaction logs as human-readable JSONL for inspection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for idx, tr in enumerate(logs):
            row = {
                "row_id": idx,
                "session_step": tr.obs.step,
                "action_item_id": tr.action,
                "category": int(env.catalog.categories[tr.action]),
                "is_trap_item": bool(env.catalog.is_trap[tr.action]),
                "reward": round(tr.reward, 4),
                "done": tr.done,
                "logging_propensity": round(tr.logging_propensity, 5),
                "user_obs": [round(float(v), 3) for v in tr.obs.user_obs],
                "category_fatigue": [round(float(v), 3) for v in tr.obs.category_fatigue],
            }
            f.write(json.dumps(row) + "\n")


def train_online_policy_with_curve(
    env: RecSysEnv,
    policy: BasePolicy,
    total_episodes: int = 360,
    eval_every: int = 40,
    eval_episodes: int = 60,
) -> list[dict[str, float]]:
    """Train an online policy in chunks, evaluating on held-out users after each chunk."""
    curve: list[dict[str, float]] = []
    # Step 0 baseline before any online updates
    m0 = evaluate_policy(env, policy, n_episodes=eval_episodes, seed_offset=10_000, greedy=True)
    curve.append({"episode": 0.0, "return": m0.mean_return, "trap_pct": 100.0 * m0.trap_rate})

    trained = 0
    while trained < total_episodes:
        chunk = min(eval_every, total_episodes - trained)
        evaluate_policy(
            env,
            policy,
            n_episodes=chunk,
            seed_offset=100 + trained,
            online_update=True,
            greedy=False,
        )
        trained += chunk
        m = evaluate_policy(env, policy, n_episodes=eval_episodes, seed_offset=10_000, greedy=True)
        curve.append(
            {"episode": float(trained), "return": m.mean_return, "trap_pct": 100.0 * m.trap_rate}
        )
    return curve


def train_cql_with_eval_curve(
    env: RecSysEnv,
    logs: list[LoggedTransition],
    total_epochs: int = 18,
    eval_every: int = 3,
    eval_episodes: int = 60,
) -> tuple[CQLOfflineRecPolicy, list[dict[str, float]]]:
    """Train CQL strictly offline and evaluate checkpoints every `eval_every` epochs."""
    cql = CQLOfflineRecPolicy(
        env.pair_feature_dim,
        env.n_items,
        cfg=CQLConfig(epochs=eval_every, cql_alpha=0.25, seed=42),
    )
    curve: list[dict[str, float]] = []
    m0 = evaluate_policy(env, cql, n_episodes=eval_episodes, seed_offset=10_000, greedy=True)
    curve.append(
        {
            "epoch": 0.0,
            "td_loss": 0.0,
            "cql_penalty": 0.0,
            "eval_return": m0.mean_return,
            "trap_pct": 100.0 * m0.trap_rate,
        }
    )

    done_epochs = 0
    while done_epochs < total_epochs:
        step_epochs = min(eval_every, total_epochs - done_epochs)
        cql.cfg.epochs = step_epochs
        hist = cql.train_offline(logs, verbose=False)
        done_epochs += step_epochs
        m = evaluate_policy(env, cql, n_episodes=eval_episodes, seed_offset=10_000, greedy=True)
        last = hist[-1]
        rec = {
            "epoch": float(done_epochs),
            "td_loss": last["td_loss"],
            "cql_penalty": last["cql_penalty"],
            "eval_return": m.mean_return,
            "trap_pct": 100.0 * m.trap_rate,
        }
        curve.append(rec)
        print(
            f"  [cql offline] epoch {done_epochs:>2d}/{total_epochs} | td={rec['td_loss']:.3f} | "
            f"cql_pen={rec['cql_penalty']:.3f} | heldout_return={rec['eval_return']:6.2f} | "
            f"trap%={rec['trap_pct']:4.1f}%",
            flush=True,
        )
    return cql, curve


def plot_domain_learning_curves(
    mode: str,
    online_curves: dict[str, list[dict[str, float]]],
    ppo_history: list[dict[str, float]],
    cql_curve: list[dict[str, float]],
    out_path: Path,
) -> None:
    """Create a crisp 3-panel training curve figure for one domain (`feed` or `ecommerce`)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)
    title_label = "Content / Feed" if mode == "feed" else "E-commerce / Marketplace"
    fig.suptitle(f"RL-RecSys Training Curves — {title_label} Mode", fontsize=14, fontweight="bold")

    # Panel 1: Online Bandits vs Baselines across training episodes
    ax1 = axes[0]
    colors = {
        "popularity": "#94a3b8",
        "supervised_ctr": "#ef4444",
        "linucb": "#2563eb",
        "neural_ts": "#7c3aed",
    }
    for name, pts in online_curves.items():
        xs = [p["episode"] for p in pts]
        ys = [p["return"] for p in pts]
        ax1.plot(xs, ys, marker="o", linewidth=2.2, label=name, color=colors.get(name))
    ax1.set_title("1. Online Learning (Baselines & Bandits)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Online Training Sessions (Episodes)")
    ax1.set_ylabel("Held-Out Session Return")
    ax1.grid(alpha=0.3)
    ax1.legend(frameon=True, fontsize=9)

    # Panel 2: Session-GRU PPO return & value loss across updates
    ax2 = axes[1]
    u_xs = [p["update"] for p in ppo_history]
    u_ret = [p["mean_return"] for p in ppo_history]
    u_ent = [p["entropy"] for p in ppo_history]
    ax2.plot(u_xs, u_ret, color="#059669", linewidth=2.2, label="Session Return")
    ax2.set_title("2. Session-GRU PPO (Online RL)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("PPO Update Step (16 sessions/update)")
    ax2.set_ylabel("Mean Session Return", color="#059669")
    ax2.grid(alpha=0.3)
    ax2_r = ax2.twinx()
    ax2_r.plot(u_xs, u_ent, color="#f59e0b", linestyle="--", linewidth=1.6, label="Policy Entropy")
    ax2_r.set_ylabel("Policy Entropy (Exploration)", color="#d97706")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8.5)

    # Panel 3: Offline CQL held-out return vs offline gradient epochs (ZERO live env steps!)
    ax3 = axes[2]
    c_ep = [p["epoch"] for p in cql_curve]
    c_ret = [p["eval_return"] for p in cql_curve]
    c_trap = [p["trap_pct"] for p in cql_curve]
    ax3.plot(c_ep, c_ret, marker="s", color="#0891b2", linewidth=2.2, label="Held-Out Return")
    ax3.set_title("3. Offline CQL (Static Logs Only!)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Offline Training Epoch on Legacy Logs")
    ax3.set_ylabel("Held-Out Session Return", color="#0891b2")
    ax3.grid(alpha=0.3)
    ax3_r = ax3.twinx()
    ax3_r.plot(c_ep, c_trap, marker="^", color="#dc2626", linestyle=":", linewidth=1.8, label="Trap %")
    ax3_r.set_ylabel("Clickbait / Low-Margin Trap %", color="#dc2626")
    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=8.5)

    plt.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_benchmark_comparison(
    all_metrics: dict[str, list[EvalMetrics]],
    out_path: Path,
) -> None:
    """Create 2x2 grouped bar comparison across Feed & E-commerce (Return & Trap %)."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.5), dpi=150)
    fig.suptitle(
        "All 7 RecSys Algorithms Compared on 200 Held-Out User Sessions",
        fontsize=14,
        fontweight="bold",
    )

    palette = ["#94a3b8", "#64748b", "#ef4444", "#2563eb", "#7c3aed", "#059669", "#0891b2"]

    for row_idx, mode in enumerate(("feed", "ecommerce")):
        metrics = all_metrics[mode]
        names = [m.policy_name for m in metrics]
        returns = [m.mean_return for m in metrics]
        traps = [100.0 * m.trap_rate for m in metrics]
        mode_title = "Content / Feed" if mode == "feed" else "E-commerce / Marketplace"

        ax_ret = axes[row_idx, 0]
        bars = ax_ret.bar(names, returns, color=palette[: len(names)])
        ax_ret.set_title(
            f"{mode_title} — Mean Session Return (Higher is Better)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_ret.set_ylabel("Return / Profit")
        ax_ret.set_ylim(0, max(returns) * 1.15)
        ax_ret.tick_params(axis="x", rotation=22)
        ax_ret.grid(axis="y", alpha=0.3)
        for b, val in zip(bars, returns, strict=True):
            ax_ret.text(
                b.get_x() + b.get_width() / 2,
                val + max(returns) * 0.02,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        ax_trap = axes[row_idx, 1]
        bars_t = ax_trap.bar(names, traps, color=palette[: len(names)])
        ax_trap.set_title(
            f"{mode_title} — Clickbait / Low-Margin Trap % (Lower is Better)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_trap.set_ylabel("Trap Rate (%)")
        ax_trap.set_ylim(0, max(traps) * 1.15)
        ax_trap.tick_params(axis="x", rotation=22)
        ax_trap.grid(axis="y", alpha=0.3)
        for b, val in zip(bars_t, traps, strict=True):
            ax_trap.text(
                b.get_x() + b.get_width() / 2,
                val + max(traps) * 0.02,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_ope_validation(
    ope_results: dict[str, list[tuple[OPEReport, float]]],
    out_path: Path,
) -> None:
    """Compare Off-Policy Estimators (DM, IPS, Doubly Robust) against True Online Step Reward."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)
    fig.suptitle(
        "Off-Policy Evaluation (Predicting Performance From Historical Logs Before Deploying)",
        fontsize=13,
        fontweight="bold",
    )

    for col_idx, mode in enumerate(("feed", "ecommerce")):
        ax = axes[col_idx]
        entries = ope_results[mode]
        names = [rep.policy_name for rep, _ in entries]
        x = np.arange(len(names))
        w = 0.2

        dm = [rep.dm_estimate for rep, _ in entries]
        ips = [rep.clipped_ips_estimate for rep, _ in entries]
        dr = [rep.dr_estimate for rep, _ in entries]
        true_r = [tr for _, tr in entries]

        ax.bar(x - 1.5 * w, dm, width=w, label="Direct Method (DM)", color="#94a3b8")
        ax.bar(x - 0.5 * w, ips, width=w, label="Clipped IPS", color="#f59e0b")
        ax.bar(x + 0.5 * w, dr, width=w, label="Doubly Robust (DR)", color="#2563eb")
        ax.bar(x + 1.5 * w, true_r, width=w, label="True Online Step Reward", color="#059669")

        mode_title = "Content / Feed" if mode == "feed" else "E-commerce / Marketplace"
        ax.set_title(f"{mode_title} — Predicted vs. Actual Step Reward", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel("Mean Reward per Recommendation Step")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

    plt.tight_layout(rect=(0, 0, 1, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_all(runs_dir: Path, online_episodes: int, ppo_updates: int, cql_epochs: int) -> None:
    data_dir = runs_dir / "data"
    logs_dir = runs_dir / "training_logs"
    charts_dir = runs_dir / "charts"
    ckpt_root = runs_dir / "checkpoints"
    for d in (data_dir, logs_dir, charts_dir, ckpt_root):
        d.mkdir(parents=True, exist_ok=True)

    all_metrics: dict[str, list[EvalMetrics]] = {}
    ope_results: dict[str, list[tuple[OPEReport, float]]] = {}

    for mode in ("feed", "ecommerce"):
        print(f"\n==================== TRAINING & LOGGING: mode={mode!r} ====================", flush=True)
        env = RecSysEnv(EnvConfig(mode=mode, seed=42))  # type: ignore[arg-type]

        rnd = RandomPolicy(seed=1)
        pop = PopularityPolicy(env.n_items, seed=2)
        ctr = GreedySupervisedCTRPolicy(env.pair_feature_dim, lr=0.06, epsilon=0.08, seed=3)
        linucb = LinUCBPolicy(env.n_items, env.cfg.latent_dim, alpha=0.8, l2_reg=1.0, seed=4)
        nts = NeuralThompsonBandit(
            env.pair_feature_dim, env.n_items, hidden_dim=24, v_scale=0.35, seed=5
        )

        # 1. Online training curves for baselines & contextual bandits
        online_curves: dict[str, list[dict[str, float]]] = {}
        for pol in (pop, ctr, linucb, nts):
            curve = train_online_policy_with_curve(
                env, pol, total_episodes=online_episodes, eval_every=40, eval_episodes=60
            )
            online_curves[pol.name] = curve
            print(
                f"  [online {pol.name:<14s}] ep 0 -> {curve[0]['return']:5.2f} | "
                f"ep {online_episodes} -> {curve[-1]['return']:5.2f} "
                f"(trap%={curve[-1]['trap_pct']:4.1f}%)",
                flush=True,
            )
        (logs_dir / f"{mode}_online_curves.json").write_text(
            json.dumps(online_curves, indent=2), encoding="utf-8"
        )

        # 2. Online Session-GRU PPO training
        ppo = PPORecPolicy(
            env.state_dim,
            env.pair_feature_dim,
            env.n_items,
            cfg=PPOConfig(total_updates=ppo_updates, episodes_per_update=16, seed=42),
        )
        ppo_hist = ppo.train_on_env(env, total_updates=ppo_updates, verbose=True)
        with (logs_dir / f"{mode}_ppo_steps.jsonl").open("w", encoding="utf-8") as f:
            for row in ppo_hist:
                f.write(json.dumps(row) + "\n")

        # 3. Collect & SAVE historical logged dataset from legacy SupervisedCTR policy
        logs = collect_logged_dataset(
            env, ctr, n_episodes=350, seed_offset=20_000, epsilon_floor=0.25, seed=42
        )
        log_file = data_dir / f"logged_sessions_{mode}.jsonl"
        save_logged_dataset_jsonl(logs, env, log_file)
        print(f"  [dataset] Saved {len(logs):,} historical logged interactions -> {log_file}", flush=True)

        # 4. Offline CQL training strictly from `logs`
        cql, cql_curve = train_cql_with_eval_curve(
            env, logs, total_epochs=cql_epochs, eval_every=3, eval_episodes=60
        )
        with (logs_dir / f"{mode}_cql_epochs.jsonl").open("w", encoding="utf-8") as f:
            for row in cql_curve:
                f.write(json.dumps(row) + "\n")

        # 5. Save trained checkpoints for deployment
        mode_ckpt = ckpt_root / mode
        mode_ckpt.mkdir(parents=True, exist_ok=True)
        np.savez(mode_ckpt / "linucb.npz", A_inv=linucb.A_inv, b=linucb.b, theta=linucb.theta)
        torch.save({"state_dict": nts.net.state_dict(), "mu": nts.mu, "sigma": nts.sigma}, mode_ckpt / "neural_ts.pt")
        torch.save({"state_dict": ppo.net.state_dict(), "cfg": asdict(ppo.cfg)}, mode_ckpt / "ppo_session.pt")
        torch.save({"state_dict": cql.q_net.state_dict(), "cfg": asdict(cql.cfg)}, mode_ckpt / "offline_cql.pt")

        # 6. Final 200-session held-out evaluation across all 7 policies
        eval_list: list[EvalMetrics] = []
        for pol in (rnd, pop, ctr, linucb, nts, ppo, cql):
            eval_list.append(evaluate_policy(env, pol, n_episodes=200, seed_offset=10_000, greedy=True))
        all_metrics[mode] = eval_list

        # 7. Off-Policy Evaluation comparison
        rm = fit_reward_model(logs, env.pair_feature_dim, env.n_items, epochs=12, seed=42)
        mode_ope: list[tuple[OPEReport, float]] = []
        for pol in (rnd, ctr, cql):
            rep = evaluate_policy_off_policy(logs, pol, env, reward_model=rm, clip_max=10.0)
            live = evaluate_policy(env, pol, n_episodes=150, seed_offset=10_000, greedy=False)
            true_step_r = live.mean_return / max(1e-6, live.mean_session_len)
            mode_ope.append((rep, round(true_step_r, 4)))
        ope_results[mode] = mode_ope

        # 8. Plot per-domain 3-panel learning curves
        plot_domain_learning_curves(
            mode, online_curves, ppo_hist, cql_curve, charts_dir / f"{mode}_learning_curves.png"
        )

    plot_benchmark_comparison(all_metrics, charts_dir / "benchmark_comparison.png")
    plot_ope_validation(ope_results, charts_dir / "ope_validation.png")

    summary = {
        mode: [asdict(m) for m in metrics] for mode, metrics in all_metrics.items()
    }
    (runs_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nAll datasets, checkpoints, training logs, and 4 PNG charts saved under {runs_dir}/!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all RL RecSys models, save data/checkpoints, and plot graphs.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--online-episodes", type=int, default=360)
    parser.add_argument("--ppo-updates", type=int, default=45)
    parser.add_argument("--cql-epochs", type=int, default=18)
    args = parser.parse_args()

    run_all(args.runs_dir, args.online_episodes, args.ppo_updates, args.cql_epochs)


if __name__ == "__main__":
    main()
