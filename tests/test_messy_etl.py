"""Tests for Stage 7: Messy SQLite Production DB -> Causal ETL -> Propensity Recovery -> Offline CQL."""

from __future__ import annotations

from pathlib import Path

from rl_recsys.baselines import evaluate_policy
from rl_recsys.env import EnvConfig, RecSysEnv
from rl_recsys.messy_etl import generate_messy_production_db, run_messy_db_etl
from rl_recsys.offline import CQLConfig, CQLOfflineRecPolicy


def test_messy_db_etl_deduplicates_detects_position_bias_and_beats_naive_clicks(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "messy_test.db"
    env = RecSysEnv(EnvConfig(mode="ecommerce", seed=42))

    db_stats = generate_messy_production_db(
        env, db_path=db_path, n_users=120, sessions_per_user=3, seed=42
    )
    assert db_path.exists()
    assert db_stats.duplicate_impressions_injected > 0
    assert db_stats.raw_orders > 0
    assert db_stats.raw_returns > 0
    # Popularity bias should concentrate impressions heavily on the top 20% items
    assert db_stats.top_20pct_item_impression_share > 0.35

    naive_logs, _ = run_messy_db_etl(db_path, env, reward_mode="naive_clicks", seed=42)
    biz_logs, report = run_messy_db_etl(db_path, env, reward_mode="business", seed=42)

    assert report.duplicates_removed > 0
    assert report.deduped_impressions < report.raw_impressions
    assert report.delayed_orders_attributed > 0
    assert report.returns_penalized > 0
    # Top slot (0) must show higher observed CTR than bottom slot (4) due to position bias
    assert report.slot_ctr[0] > report.slot_ctr[4]
    # Trap items suffer a significantly higher return rate than quality items
    assert report.trap_return_rate > report.quality_return_rate
    # Recovered propensities must be valid probabilities in (0, 1]
    assert all(0.0 < tr.logging_propensity <= 1.0 for tr in biz_logs)
    assert report.mean_propensity_accuracy_top5 > 0.45

    # Offline CQL (debiased with IPW + tuned alpha=0.03) trained on engineered business rewards
    # MUST clearly beat CQL trained on naive clicks on the exact same messy SQLite DB!
    cql_naive = CQLOfflineRecPolicy(
        env.pair_feature_dim,
        env.n_items,
        cfg=CQLConfig(epochs=12, gamma=0.65, cql_alpha=0.03, seed=42),
    )
    cql_naive.train_offline(naive_logs, use_ipw=True)

    cql_biz = CQLOfflineRecPolicy(
        env.pair_feature_dim,
        env.n_items,
        cfg=CQLConfig(epochs=12, gamma=0.65, cql_alpha=0.03, seed=42),
    )
    cql_biz.train_offline(biz_logs, use_ipw=True)

    m_naive = evaluate_policy(env, cql_naive, n_episodes=80, seed_offset=10_000, greedy=True)
    m_biz = evaluate_policy(env, cql_biz, n_episodes=80, seed_offset=10_000, greedy=True)
    assert m_biz.mean_return > m_naive.mean_return + 2.5
    assert m_biz.trap_rate < m_naive.trap_rate
