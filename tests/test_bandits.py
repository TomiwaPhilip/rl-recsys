"""Tests for Stage 2: LinUCB (Sherman-Morrison exactness + optimism) and Neural Thompson Sampling."""

from __future__ import annotations

import numpy as np

from rl_recsys.bandits import LinUCBPolicy, NeuralThompsonBandit, _linucb_context_matrix
from rl_recsys.baselines import GreedySupervisedCTRPolicy, evaluate_policy
from rl_recsys.env import EnvConfig, RecSysEnv


def test_linucb_sherman_morrison_matches_exact_matrix_inverse() -> None:
    """Verify our O(d^2) Sherman-Morrison inverse update equals exact `np.linalg.inv(lambda*I + X^T X)`."""
    env = RecSysEnv(EnvConfig(mode="feed", seed=42))
    pol = LinUCBPolicy(env.n_items, env.cfg.latent_dim, alpha=0.8, l2_reg=1.0, seed=0)

    xs: list[np.ndarray] = []
    rs: list[float] = []
    target_item = 3

    for ep in range(12):
        obs = env.reset(seed=100 + ep)
        x = _linucb_context_matrix(obs, env)[target_item]
        next_obs, r, done, info = env.step(target_item)
        pol.update(obs, target_item, r, next_obs, done, info, env)
        xs.append(x)
        rs.append(r)

    X = np.stack(xs)
    R = np.array(rs)
    exact_A = np.eye(pol.ctx_dim) + X.T @ X
    exact_A_inv = np.linalg.inv(exact_A)
    exact_theta = exact_A_inv @ (X.T @ R)

    assert np.allclose(pol.A_inv[target_item], exact_A_inv, atol=1e-6)
    assert np.allclose(pol.theta[target_item], exact_theta, atol=1e-6)


def test_linucb_optimism_gives_higher_uncertainty_to_cold_start_items() -> None:
    env = RecSysEnv(EnvConfig(mode="ecommerce", seed=42))
    pol = LinUCBPolicy(env.n_items, env.cfg.latent_dim, alpha=1.0, l2_reg=1.0, seed=0)

    # Repeatedly observe item 2, never observe item 3
    for ep in range(20):
        obs = env.reset(seed=200 + ep)
        next_obs, r, done, info = env.step(2)
        pol.update(obs, 2, r, next_obs, done, info, env)

    obs = env.reset(seed=999)
    _, _, stds = pol.score_items(obs, env, greedy=False)
    # Unseen item 3 MUST have strictly higher exploration uncertainty than heavily-seen item 2
    assert stds[3] > stds[2]


def test_bandits_beat_supervised_ctr_and_avoid_traps() -> None:
    env = RecSysEnv(EnvConfig(mode="feed", seed=42))
    ctr_pol = GreedySupervisedCTRPolicy(env.pair_feature_dim, lr=0.06, epsilon=0.08, seed=1)
    linucb = LinUCBPolicy(env.n_items, env.cfg.latent_dim, alpha=0.8, l2_reg=1.0, seed=2)
    neural_ts = NeuralThompsonBandit(env.pair_feature_dim, env.n_items, hidden_dim=24, v_scale=0.35, seed=3)

    for pol in (ctr_pol, linucb, neural_ts):
        evaluate_policy(env, pol, n_episodes=200, seed_offset=100, online_update=True, greedy=False)

    m_ctr = evaluate_policy(env, ctr_pol, n_episodes=100, seed_offset=10_000)
    m_ucb = evaluate_policy(env, linucb, n_episodes=100, seed_offset=10_000)
    m_nts = evaluate_policy(env, neural_ts, n_episodes=100, seed_offset=10_000)

    # Both Contextual Bandits optimize true reward -> beat click-only SupervisedCTR & slash trap rate!
    assert m_ucb.mean_return > m_ctr.mean_return + 2.0
    assert m_nts.mean_return > m_ctr.mean_return + 1.0
    assert m_ucb.trap_rate < m_ctr.trap_rate
