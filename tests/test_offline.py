"""Tests for Stage 4: Offline CQL training and IPS / Doubly Robust Off-Policy Evaluation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rl_recsys.baselines import GreedySupervisedCTRPolicy, RandomPolicy, evaluate_policy
from rl_recsys.env import EnvConfig, RecSysEnv
from rl_recsys.offline import (
    CQLConfig,
    CQLOfflineRecPolicy,
    collect_logged_dataset,
    cql_conservative_penalty,
    evaluate_policy_off_policy,
)


def test_cql_penalty_is_non_negative_and_zero_when_logged_action_dominates() -> None:
    q = torch.tensor([[1.0, 2.0, 0.5]])
    mask = torch.tensor([[True, True, True]])
    # Logged action is index 1 (value 2.0), logsumexp > max -> strictly positive penalty
    pen = cql_conservative_penalty(q, torch.tensor([1]), mask)
    assert float(pen.item()) > 0.0

    # If logged action is way higher than other actions, logsumexp(Q) - Q(a) -> 0
    q_dom = torch.tensor([[-20.0, 10.0, -20.0]])
    pen_dom = cql_conservative_penalty(q_dom, torch.tensor([1]), mask)
    assert float(pen_dom.item()) == pytest.approx(0.0, abs=1e-5)


def test_offline_cql_beats_logging_policy_and_ope_ranks_policies_correctly() -> None:
    env = RecSysEnv(EnvConfig(mode="feed", seed=42))
    legacy = GreedySupervisedCTRPolicy(env.pair_feature_dim, lr=0.06, epsilon=0.10, seed=1)
    evaluate_policy(env, legacy, n_episodes=120, seed_offset=100, online_update=True, greedy=False)

    logs = collect_logged_dataset(
        env, legacy, n_episodes=260, seed_offset=20_000, epsilon_floor=0.25, seed=42
    )
    assert len(logs) > 500
    assert all(0.0 < t.logging_propensity <= 1.0 for t in logs)

    # Train CQL strictly offline (zero env interactions during train_offline)
    cql = CQLOfflineRecPolicy(
        env.pair_feature_dim, env.n_items, cfg=CQLConfig(epochs=14, cql_alpha=0.25, seed=42)
    )
    hist = cql.train_offline(logs)
    assert len(hist) == 14

    m_legacy = evaluate_policy(env, legacy, n_episodes=80, seed_offset=10_000, greedy=True)
    m_cql = evaluate_policy(env, cql, n_episodes=80, seed_offset=10_000, greedy=True)
    assert m_cql.mean_return > m_legacy.mean_return + 4.0
    assert m_cql.trap_rate < m_legacy.trap_rate

    # Doubly Robust OPE must rank CQL above Random using ONLY the static logs!
    ope_rnd = evaluate_policy_off_policy(logs, RandomPolicy(seed=0), env)
    ope_cql = evaluate_policy_off_policy(logs, cql, env)
    assert np.isfinite(ope_cql.dr_estimate)
    assert ope_cql.dr_estimate > ope_rnd.dr_estimate
