r"""Stage 2: Contextual Bandits (LinUCB & Neural Thompson Sampling).

=============================================================================
TOP-TO-BOTTOM TEACHING GUIDE
=============================================================================

1. WHY CONTEXTUAL BANDITS? (THE #1 DEPLOYED RL FAMILY IN PRODUCTION RECSYS)
   In Stage 1, `SupervisedCTR` failed in two huge ways:
     (a) It trained on *clicks* instead of true reward (watch time / profit),
         so it kept recommending clickbait & low-margin traps.
     (b) It had no principled way to explore new/cold-start items.

   A **Contextual Bandit** solves both:
     - It directly predicts the true reward `r_t` given context `x_{t,a}`.
     - It tracks **uncertainty** about each item's reward: items we rarely showed
       have HIGH uncertainty, so the bandit intentionally tests them to discover
       hidden gems (like newly launched cold-start items!).

2. HOW LINUCB WORKS ("OPTIMISM IN THE FACE OF UNCERTAINTY")
   For each item `a`, we fit a regularized linear model predicting reward `r`
   from a compact context vector `x` (user profile + fatigue + novelty + margin).

   EQUATIONS (unpacked symbol by symbol):
     (1) Ridge Regression Weight Estimate:
             theta_a = A_a^{-1} b_a
         - A_a : (d x d) matrix tracking how much data we've seen in every
                 feature direction. Starts at `lambda * I` (ridge prior).
         - b_a : (d,) vector accumulating `reward * x` for item `a`.
         - theta_a : estimated weight vector predicting `r_hat = theta_a · x`.

     (2) Upper Confidence Bound (UCB) Score:
             score(a) = (theta_a · x)  +  alpha * sqrt( x^T A_a^{-1} x )
                        \___________/     \_____________________________/
                        Exploitation:      Exploration bonus:
                        expected reward    uncertainty in direction x!
         - If we have shown item `a` to similar users many times, `A_a` is large
           so `A_a^{-1}` is small -> uncertainty bonus shrinks toward 0.
         - If item `a` is a BRAND-NEW cold-start item, `A_a = lambda * I` ->
           `sqrt(x^T A_a^{-1} x)` is HUGE -> LinUCB immediately tests it!
         - `alpha` controls exploration appetite (0 = pure greedy, 0.5-1.5 = balanced).

     (3) Fast Online Update (Sherman-Morrison Rank-1 Formula):
         After recommending `a` and seeing reward `r`:
             A_a <- A_a + x x^T
             b_a <- b_a + r * x
         Instead of inverting `A_a` from scratch (O(d^3)) every step,
         Sherman-Morrison updates `A_inv = A_a^{-1}` directly in O(d^2):
             A_inv <- A_inv - (A_inv x x^T A_inv) / (1 + x^T A_inv x)

3. HOW NEURAL THOMPSON SAMPLING WORKS (NONLINEAR FEATURES + BAYESIAN EXPLORATION)
   Linear models can't capture complex nonlinear interactions. Neural Thompson
   Sampling splits the problem in two:
     (a) A PyTorch MLP backbone `phi(x)` learns a rich hidden representation
         of `(user, session_state, item_id, item_features)`.
     (b) On top of that last hidden layer, we maintain a Bayesian Gaussian
         posterior over output weights:
             w ~ Normal( mu, v^2 * Sigma )
         where `Sigma = (lambda * I + sum phi phi^T)^{-1}` and `mu = Sigma * b`.
     (c) **Thompson Sampling Rule:** On each decision, DRAW ONE random weight
         vector `w_tilde ~ Normal(mu, v^2 * Sigma)` and pick `argmax_a w_tilde · phi(x_a)`.
         Uncertain items have wide variance in `w_tilde`, so they naturally get
         sampled and explored in exact proportion to their probability of being best!
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rl_recsys.baselines import BasePolicy
from rl_recsys.env import RecObs, RecSysEnv, StepInfo


def _linucb_context_matrix(obs: RecObs, env: RecSysEnv) -> np.ndarray:
    """Compact per-item context vector `x_{t,a}` of shape `(n_items, d_ctx)` for LinUCB.

    Includes: bias `1.0`, user profile `u_obs`, category fatigue for item `a`,
    unseen-category novelty flag, and normalized margin proxy.
    """
    n = env.n_items
    cats = env.catalog.categories
    bias = np.ones((n, 1), dtype=np.float64)
    u_tile = np.broadcast_to(obs.user_obs.astype(np.float64), (n, env.cfg.latent_dim))
    item_fatigue = obs.category_fatigue[cats].astype(np.float64).reshape(n, 1)
    # Infer seen categories from recent_items so function stays pure given `obs`
    seen_cats = {int(cats[i]) for i in obs.recent_items}
    novelty = np.array(
        [0.0 if int(c) in seen_cats else 1.0 for c in cats], dtype=np.float64
    ).reshape(n, 1)
    margin = (env.catalog.margin / 2.5).astype(np.float64).reshape(n, 1)
    return np.concatenate([bias, u_tile, item_fatigue, novelty, margin], axis=1)


class LinUCBPolicy(BasePolicy):
    """Disjoint LinUCB contextual bandit with O(d^2) Sherman-Morrison online updates."""

    name = "linucb"

    def __init__(
        self,
        n_items: int,
        latent_dim: int,
        alpha: float = 0.75,
        l2_reg: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.n_items = n_items
        self.ctx_dim = 1 + latent_dim + 3  # [1, u_obs, fatigue, novelty, margin]
        self.alpha = alpha
        self.l2_reg = l2_reg
        self.rng = np.random.default_rng(seed)

        # Initialize A_inv = (1 / lambda) * I and b = 0 for every item
        self.A_inv = np.broadcast_to(
            (1.0 / l2_reg) * np.eye(self.ctx_dim, dtype=np.float64),
            (n_items, self.ctx_dim, self.ctx_dim),
        ).copy()
        self.b = np.zeros((n_items, self.ctx_dim), dtype=np.float64)
        self.theta = np.zeros((n_items, self.ctx_dim), dtype=np.float64)

    def reset_items(self, item_indices: list[int]) -> None:
        """Reset posterior for newly launched cold-start items so LinUCB explores them immediately."""
        for idx in item_indices:
            self.A_inv[idx] = (1.0 / self.l2_reg) * np.eye(self.ctx_dim, dtype=np.float64)
            self.b[idx] = 0.0
            self.theta[idx] = 0.0

    def score_items(
        self, obs: RecObs, env: RecSysEnv, greedy: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(ucb_scores, mean_estimates, std_bonuses)` for all items."""
        X = _linucb_context_matrix(obs, env)  # (n_items, d)
        # Expected reward: theta_a · x_a
        means = np.einsum("ij,ij->i", self.theta, X)
        if greedy or self.alpha <= 0.0:
            stds = np.zeros_like(means)
            return means, means, stds
        # Uncertainty: sqrt( x_a^T A_a^{-1} x_a )
        Ax = np.einsum("ijk,ik->ij", self.A_inv, X)
        variances = np.maximum(0.0, np.einsum("ij,ij->i", X, Ax))
        stds = np.sqrt(variances)
        return means + self.alpha * stds, means, stds

    def select_action(self, obs: RecObs, env: RecSysEnv, greedy: bool = False) -> int:
        ucb, _, _ = self.score_items(obs, env, greedy=greedy)
        masked = np.where(obs.available_mask, ucb, -1e9)
        return int(np.argmax(masked))

    def action_probs(self, obs: RecObs, env: RecSysEnv) -> np.ndarray:
        """Softmax exploration distribution over UCB scores (smooth propensities for OPE)."""
        ucb, _, _ = self.score_items(obs, env, greedy=True)
        logits = np.where(obs.available_mask, ucb * 2.5, -1e9)
        logits -= np.max(logits)
        exp_l = np.where(obs.available_mask, np.exp(logits), 0.0)
        return exp_l / max(1e-12, float(exp_l.sum()))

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
        x = _linucb_context_matrix(obs, env)[action]  # (d,)
        A_inv_a = self.A_inv[action]
        Ax = A_inv_a @ x
        denom = 1.0 + float(x @ Ax)
        # Sherman-Morrison rank-1 inverse update
        self.A_inv[action] = A_inv_a - np.outer(Ax, Ax) / denom
        self.b[action] += reward * x
        self.theta[action] = self.A_inv[action] @ self.b[action]


class _RewardFeatureNet(nn.Module):
    """Small nonlinear encoder `phi(x)` + linear reward head for Neural Thompson Sampling."""

    def __init__(self, in_dim: int, n_items: int, embed_dim: int = 8, hidden_dim: int = 32) -> None:
        super().__init__()
        self.item_emb = nn.Embedding(n_items, embed_dim)
        self.fc1 = nn.Linear(in_dim + embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def encode(self, pair_feats: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        emb = self.item_emb(item_ids)
        h = F.relu(self.fc1(torch.cat([pair_feats, emb], dim=-1)))
        return F.relu(self.fc2(h))

    def forward(self, pair_feats: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(pair_feats, item_ids)).squeeze(-1)


class NeuralThompsonBandit(BasePolicy):
    """Neural Linear / Bayesian Last-Layer Thompson Sampling Contextual Bandit."""

    name = "neural_ts"

    def __init__(
        self,
        pair_feature_dim: int,
        n_items: int,
        hidden_dim: int = 24,
        v_scale: float = 0.35,
        l2_reg: float = 1.0,
        lr: float = 3e-3,
        train_every: int = 16,
        buffer_size: int = 4000,
        seed: int = 0,
    ) -> None:
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_items = n_items
        self.hidden_dim = hidden_dim
        self.v_scale = v_scale
        self.l2_reg = l2_reg
        self.train_every = train_every

        self.net = _RewardFeatureNet(pair_feature_dim, n_items, embed_dim=8, hidden_dim=hidden_dim)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-4)

        # Bayesian last-layer posterior over `hidden_dim + 1` (with bias)
        self.last_dim = hidden_dim + 1
        self.sigma_inv = l2_reg * np.eye(self.last_dim, dtype=np.float64)
        self.sigma = (1.0 / l2_reg) * np.eye(self.last_dim, dtype=np.float64)
        self.b = np.zeros(self.last_dim, dtype=np.float64)
        self.mu = np.zeros(self.last_dim, dtype=np.float64)

        self.buffer: deque[tuple[np.ndarray, int, float]] = deque(maxlen=buffer_size)
        self._steps_seen = 0

    @torch.no_grad()
    def _phi_all(self, obs: RecObs, env: RecSysEnv) -> np.ndarray:
        feats = torch.from_numpy(env.build_pair_features(obs))
        ids = torch.arange(env.n_items, dtype=torch.long)
        h = self.net.encode(feats, ids).numpy().astype(np.float64)
        return np.concatenate([h, np.ones((env.n_items, 1), dtype=np.float64)], axis=1)

    def _refit_bayesian_head(self) -> None:
        """Recompute exact Gaussian posterior `N(mu, v^2 * Sigma)` over recent replay features."""
        if len(self.buffer) < 16:
            return
        sample = list(self.buffer)[-1000:]
        feats = torch.from_numpy(np.stack([s[0] for s in sample]))
        ids = torch.tensor([s[1] for s in sample], dtype=torch.long)
        rewards = np.array([s[2] for s in sample], dtype=np.float64)

        with torch.no_grad():
            h = self.net.encode(feats, ids).numpy().astype(np.float64)
        phi = np.concatenate([h, np.ones((len(sample), 1), dtype=np.float64)], axis=1)

        precision = self.l2_reg * np.eye(self.last_dim, dtype=np.float64) + phi.T @ phi
        self.sigma_inv = precision
        self.sigma = np.linalg.inv(precision)
        self.b = phi.T @ rewards
        self.mu = self.sigma @ self.b

    def select_action(self, obs: RecObs, env: RecSysEnv, greedy: bool = False) -> int:
        phi = self._phi_all(obs, env)  # (n_items, last_dim)
        if greedy or self.v_scale <= 0.0:
            w = self.mu
        else:
            # Thompson Sampling: draw one weight vector from the posterior Gaussian!
            cov = (self.v_scale**2) * self.sigma
            # Symmetrize & add tiny jitter for numerical Cholesky stability
            cov = 0.5 * (cov + cov.T) + 1e-6 * np.eye(self.last_dim)
            w = self.rng.multivariate_normal(self.mu, cov)
        scores = phi @ w
        masked = np.where(obs.available_mask, scores, -1e9)
        return int(np.argmax(masked))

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
        x_a = env.build_pair_features(obs)[action]
        self.buffer.append((x_a, action, reward))
        self._steps_seen += 1

        # Incremental Bayesian last-layer rank-1 update every single step
        phi_a = self._phi_all(obs, env)[action]
        Sx = self.sigma @ phi_a
        denom = 1.0 + float(phi_a @ Sx)
        self.sigma = self.sigma - np.outer(Sx, Sx) / denom
        self.b += reward * phi_a
        self.mu = self.sigma @ self.b

        # Periodically update the neural encoder `phi(x)` via mini-batch SGD, then refit head
        if self._steps_seen % self.train_every == 0 and len(self.buffer) >= 64:
            batch_size = min(64, len(self.buffer))
            idxs = self.rng.choice(len(self.buffer), size=batch_size, replace=False)
            xs = torch.from_numpy(np.stack([self.buffer[i][0] for i in idxs]))
            a_ids = torch.tensor([self.buffer[i][1] for i in idxs], dtype=torch.long)
            rs = torch.tensor([self.buffer[i][2] for i in idxs], dtype=torch.float32)

            self.optimizer.zero_grad(set_to_none=True)
            preds = self.net(xs, a_ids)
            loss = F.mse_loss(preds, rs)
            loss.backward()
            self.optimizer.step()

            if self._steps_seen % (self.train_every * 4) == 0:
                self._refit_bayesian_head()
