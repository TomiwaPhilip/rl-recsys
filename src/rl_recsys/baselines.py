"""Stage 1 Baselines: Random, Popularity, and Greedy Supervised CTR.

=============================================================================
TOP-TO-BOTTOM TEACHING GUIDE
=============================================================================

WHY BUILD BASELINES BEFORE RL?
  Every real RecSys team starts with simple baselines — and understanding *how*
  and *why* they fail tells you exactly what Reinforcement Learning needs to fix:

  1. RandomPolicy:
       Sanity-check lower bound. Explores everything, personalizes nothing.
  2. PopularityPolicy:
       Recommends whichever items got the highest historical click rate overall.
       Fails on personalization, triggers category fatigue, falls hard for
       clickbait traps, and NEVER discovers new cold-start items!
  3. GreedySupervisedCTRPolicy:
       Predicts `P(click | user, item)` via online logistic regression and
       greedily picks `argmax_i P(click | user, item_i)`.
       Even though it personalizes well, it STILL falls into two classic traps:
         - It optimizes *clicks* (not watch-time / profit / retention), so it
           gets fooled by clickbait / low-margin loss-leader items!
         - It has ZERO principled exploration (so cold-start items stay invisible)
           and ZERO long-term planning (so it over-exposes favorite categories).

EQUATION FOR GREEDY SUPERVISED CTR (Online Logistic Regression):
    p_hat(i) = sigmoid( w · x_i )
    Loss     = -[ y * log(p_hat) + (1 - y) * log(1 - p_hat) ] + (lambda/2) * ||w||^2
    Update   = w <- w - lr * [ (p_hat - y) * x_i + lambda * w ]

  Where:
    - x_i   : feature vector for (user, session_state, item i)
    - y     : 1 if user clicked, 0 if skipped (click supervision ONLY!)
    - w     : learned linear weights
    - lr    : learning rate
    - lambda: L2 regularization keeping weights bounded
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_recsys.env import RecObs, RecSysEnv, StepInfo, sigmoid


class BasePolicy:
    """Common interface implemented by all Baselines, Bandits, PPO, and Offline CQL."""

    name: str = "base"

    def select_action(self, obs: RecObs, env: RecSysEnv, greedy: bool = False) -> int:
        raise NotImplementedError

    def action_probs(self, obs: RecObs, env: RecSysEnv) -> np.ndarray:
        """Return probability distribution over all items (needed for Off-Policy Evaluation)."""
        chosen = self.select_action(obs, env, greedy=True)
        probs = np.zeros(env.n_items, dtype=np.float64)
        probs[chosen] = 1.0
        return probs

    def update(
        self,
        obs: RecObs,
        action: int,
        reward: float,
        next_obs: RecObs,
        done: bool,
        info: StepInfo,
        env: RecSysEnv,
    ) -> None:
        """Optional online learning hook called after every interaction."""


class RandomPolicy(BasePolicy):
    """Uniformly samples any not-yet-shown item."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(self, obs: RecObs, env: RecSysEnv, greedy: bool = False) -> int:
        valid = np.flatnonzero(obs.available_mask)
        return int(self.rng.choice(valid))

    def action_probs(self, obs: RecObs, env: RecSysEnv) -> np.ndarray:
        probs = obs.available_mask.astype(np.float64)
        return probs / probs.sum()


class PopularityPolicy(BasePolicy):
    """Tracks per-item empirical click rate (with slight Laplace smoothing) and picks the top."""

    name = "popularity"

    def __init__(self, n_items: int, seed: int = 0) -> None:
        # Prior: 0.5 clicks out of 2 impressions so unseen items start slightly below proven ones
        self.clicks = np.full(n_items, 0.5, dtype=np.float64)
        self.impressions = np.full(n_items, 2.0, dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    def select_action(self, obs: RecObs, env: RecSysEnv, greedy: bool = False) -> int:
        ctr = self.clicks / self.impressions
        scores = np.where(obs.available_mask, ctr, -1e9)
        # Tiny tie-breaking jitter
        if not greedy:
            scores = scores + self.rng.normal(0.0, 1e-4, size=scores.shape)
        return int(np.argmax(scores))

    def update(
        self,
        obs: RecObs,
        action: int,
        reward: float,
        next_obs: RecObs,
        done: bool,
        info: StepInfo,
        env: RecSysEnv,
    ) -> None:
        self.impressions[action] += 1.0
        self.clicks[action] += 1.0 if info.clicked else 0.0


class GreedySupervisedCTRPolicy(BasePolicy):
    """Online logistic CTR model trained strictly on binary clicks (the classic RecSys baseline)."""

    name = "supervised_ctr"

    def __init__(
        self,
        feature_dim: int,
        lr: float = 0.05,
        l2: float = 1e-3,
        epsilon: float = 0.05,
        seed: int = 0,
    ) -> None:
        self.w = np.zeros(feature_dim, dtype=np.float64)
        self.lr = lr
        self.l2 = l2
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    def _predict_ctr(self, feats: np.ndarray) -> np.ndarray:
        return np.asarray(sigmoid(feats @ self.w), dtype=np.float64)

    def select_action(self, obs: RecObs, env: RecSysEnv, greedy: bool = False) -> int:
        valid = np.flatnonzero(obs.available_mask)
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid))
        feats = env.build_pair_features(obs)
        ctr = self._predict_ctr(feats)
        scores = np.where(obs.available_mask, ctr, -1e9)
        return int(np.argmax(scores))

    def action_probs(self, obs: RecObs, env: RecSysEnv) -> np.ndarray:
        """Exact epsilon-greedy propensity distribution (used by IPS / Doubly Robust OPE)."""
        valid = np.flatnonzero(obs.available_mask)
        feats = env.build_pair_features(obs)
        ctr = self._predict_ctr(feats)
        best = int(np.argmax(np.where(obs.available_mask, ctr, -1e9)))
        probs = np.zeros(env.n_items, dtype=np.float64)
        probs[valid] = self.epsilon / len(valid)
        probs[best] += 1.0 - self.epsilon
        return probs

    def update(
        self,
        obs: RecObs,
        action: int,
        reward: float,
        next_obs: RecObs,
        done: bool,
        info: StepInfo,
        env: RecSysEnv,
    ) -> None:
        x = env.build_pair_features(obs)[action].astype(np.float64)
        p_hat = float(sigmoid(float(np.dot(self.w, x))))
        y = 1.0 if info.clicked else 0.0
        # Logistic regression gradient step: (p_hat - y) * x + l2 * w
        grad = (p_hat - y) * x + self.l2 * self.w
        self.w -= self.lr * grad


@dataclass
class EvalMetrics:
    """Summary metrics for evaluating any RecSys policy across many user sessions."""

    policy_name: str
    mode: str
    episodes: int
    mean_return: float
    mean_session_len: float
    ctr: float
    conversion_rate: float
    trap_rate: float
    cold_start_rate: float
    category_diversity: float


def evaluate_policy(
    env: RecSysEnv,
    policy: BasePolicy,
    n_episodes: int = 200,
    seed_offset: int = 10_000,
    online_update: bool = False,
    greedy: bool = True,
) -> EvalMetrics:
    """Run `policy` for `n_episodes` user sessions and collect rich business & RL metrics."""
    returns: list[float] = []
    lengths: list[int] = []
    diversities: list[int] = []
    total_steps = 0
    total_clicks = 0
    total_conversions = 0
    total_traps = 0
    total_cold = 0

    for ep in range(n_episodes):
        obs = env.reset(seed=seed_offset + ep)
        ep_return = 0.0
        seen_cats: set[int] = set()
        done = False

        while not done:
            action = policy.select_action(obs, env, greedy=greedy)
            next_obs, reward, done, info = env.step(action)
            if online_update:
                policy.update(obs, action, reward, next_obs, done, info, env)
            obs = next_obs
            ep_return += reward
            seen_cats.add(info.category)
            total_steps += 1
            total_clicks += int(info.clicked)
            total_conversions += int(info.converted)
            total_traps += int(info.is_trap_item)
            total_cold += int(info.is_cold_start_item)

        returns.append(ep_return)
        lengths.append(obs.step)
        diversities.append(len(seen_cats))

    return EvalMetrics(
        policy_name=policy.name,
        mode=env.cfg.mode,
        episodes=n_episodes,
        mean_return=round(float(np.mean(returns)), 3),
        mean_session_len=round(float(np.mean(lengths)), 2),
        ctr=round(total_clicks / max(1, total_steps), 3),
        conversion_rate=round(total_conversions / max(1, total_steps), 3),
        trap_rate=round(total_traps / max(1, total_steps), 3),
        cold_start_rate=round(total_cold / max(1, total_steps), 3),
        category_diversity=round(float(np.mean(diversities)), 2),
    )
