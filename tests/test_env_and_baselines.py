"""Tests for Stage 1: General-purpose RecSysEnv (feed + ecommerce) and baselines."""

from __future__ import annotations

import numpy as np
import pytest

from rl_recsys.baselines import (
    GreedySupervisedCTRPolicy,
    PopularityPolicy,
    RandomPolicy,
    evaluate_policy,
)
from rl_recsys.env import EnvConfig, RecSysEnv


@pytest.mark.parametrize("mode", ["feed", "ecommerce"])
def test_env_fatigue_no_repeat_and_cold_start(mode: str) -> None:
    env = RecSysEnv(EnvConfig(mode=mode, n_items=24, n_categories=6, max_steps=15, seed=7))  # type: ignore[arg-type]
    obs = env.reset(seed=100)
    assert obs.user_obs.shape == (8,)
    assert obs.category_fatigue.shape == (6,)
    assert obs.available_mask.all()

    feats = env.build_pair_features(obs)
    assert feats.shape == (24, env.pair_feature_dim)

    # Recommending item 0 increases fatigue for item 0's category and masks item 0 out
    cat0 = int(env.catalog.categories[0])
    next_obs, reward, _done, info = env.step(0)
    assert not next_obs.available_mask[0]
    assert next_obs.category_fatigue[cat0] > 0.0
    assert info.category == cat0
    assert reward >= 0.0

    # Re-recommending an already-shown item must fail fast
    with pytest.raises(ValueError, match="already recommended"):
        env.step(0)

    # Cold-start injection marks items cleanly and upgrades their quality
    env.catalog.inject_cold_start_items([1, 2], np.random.default_rng(99))
    assert env.catalog.is_cold_start[1] and env.catalog.is_cold_start[2]
    assert not env.catalog.is_trap[1]


def test_supervised_ctr_falls_for_trap_or_beats_random() -> None:
    """Verify baseline training & evaluation loop runs cleanly and returns valid propensities."""
    env = RecSysEnv(EnvConfig(mode="feed", seed=42))
    rnd = evaluate_policy(env, RandomPolicy(seed=0), n_episodes=60, seed_offset=500)
    pop = PopularityPolicy(env.n_items, seed=0)
    evaluate_policy(env, pop, n_episodes=80, seed_offset=100, online_update=True, greedy=False)
    pop_m = evaluate_policy(env, pop, n_episodes=60, seed_offset=500)

    ctr_pol = GreedySupervisedCTRPolicy(env.pair_feature_dim, lr=0.06, epsilon=0.1, seed=0)
    evaluate_policy(env, ctr_pol, n_episodes=100, seed_offset=100, online_update=True, greedy=False)
    ctr_m = evaluate_policy(env, ctr_pol, n_episodes=60, seed_offset=500)

    assert rnd.mean_session_len > 0
    assert pop_m.episodes == 60
    assert ctr_m.ctr >= rnd.ctr

    # Verify epsilon-greedy action_probs form a valid probability distribution over available items
    obs = env.reset(seed=777)
    probs = ctr_pol.action_probs(obs, env)
    assert np.isclose(probs.sum(), 1.0)
    assert (probs >= 0.0).all()
