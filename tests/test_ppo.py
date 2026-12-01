"""Tests for Stage 3: GAE math, SessionActorCritic masking, and PPO learning."""

from __future__ import annotations

import numpy as np
import pytest

from rl_recsys.baselines import RandomPolicy, evaluate_policy
from rl_recsys.env import EnvConfig, RecSysEnv
from rl_recsys.ppo import PPOConfig, PPORecPolicy, compute_gae


def test_gae_matches_exact_discounted_returns_when_lambda_is_one() -> None:
    """When lambda=1.0, `returns = A_t + V(s_t)` MUST equal exact Monte Carlo discounted sums."""
    rewards = [1.0, 2.0, 3.0]
    values = [0.5, 0.5, 0.5]
    dones = [False, False, True]
    gamma = 0.9

    adv, rets = compute_gae(rewards, values, dones, last_value=0.0, gamma=gamma, gae_lambda=1.0)
    expected_r2 = 3.0
    expected_r1 = 2.0 + gamma * expected_r2
    expected_r0 = 1.0 + gamma * expected_r1

    assert np.allclose(rets, [expected_r0, expected_r1, expected_r2], atol=1e-5)
    assert np.allclose(adv, rets - np.array(values), atol=1e-5)


def test_ppo_respects_available_mask_and_improves_over_random() -> None:
    env = RecSysEnv(EnvConfig(mode="feed", seed=42))
    ppo = PPORecPolicy(
        state_dim=env.state_dim,
        pair_feature_dim=env.pair_feature_dim,
        n_items=env.n_items,
        cfg=PPOConfig(total_updates=25, episodes_per_update=12, seed=42),
    )

    # Verify masked-out items always get 0 probability
    obs = env.reset(seed=55)
    obs, _, _, _ = env.step(0)
    probs = ppo.action_probs(obs, env)
    assert probs[0] == pytest.approx(0.0, abs=1e-6)
    assert np.isclose(probs.sum(), 1.0)

    history = ppo.train_on_env(env, total_updates=25)
    assert len(history) == 25

    m_rnd = evaluate_policy(env, RandomPolicy(seed=0), n_episodes=80, seed_offset=10_000)
    m_ppo = evaluate_policy(env, ppo, n_episodes=80, seed_offset=10_000, greedy=True)
    assert m_ppo.mean_return > m_rnd.mean_return + 5.0
    assert m_ppo.trap_rate < 0.10
