"""Stage 4: Offline RL (Conservative Q-Learning / CQL) & Off-Policy Evaluation (IPS & Doubly Robust).

=============================================================================
TOP-TO-BOTTOM TEACHING GUIDE
=============================================================================

1. WHY IS OFFLINE RL + OPE THE #1 REAL-WORLD RECSYS SKILL?
   In production, you almost NEVER let an untrained RL agent explore freely on
   live users. Instead, you start with a **static historical log dataset** `D`
   recorded by an existing production model (called the **logging policy** `pi_0`):
       D = { (s_i, a_i, r_i, s'_i, done_i, p_0(a_i | s_i)) }_{i=1..N}

   Two critical problems arise:
     (A) **Off-Policy Evaluation (OPE):** How do we estimate how well a NEW policy
         `pi_e` will perform *using only old logs from `pi_0`* before deploying?
     (B) **Offline RL (CQL):** How do we *train* a new RL policy strictly from
         static logs `D` without online interaction?

2. OFF-POLICY EVALUATION EQUATIONS (UNPACKED SYMBOL BY SYMBOL)

   Let `w_i = pi_e(a_i | s_i) / pi_0(a_i | s_i)` be the **importance weight**:
   "How much more (or less) likely is our NEW policy `pi_e` to pick the logged
   action `a_i` compared to the OLD logging policy `pi_0`?"

   (a) Direct Method (DM — Reward Model Only):
           V_DM(pi_e) = (1/N) * sum_i [ sum_a pi_e(a | s_i) * r_hat(s_i, a) ]
       - `r_hat(s, a)`: a supervised model predicting expected reward.
       - Low variance, BUT biased if `r_hat` is imperfect!

   (b) Inverse Propensity Scoring (IPS) & Clipped IPS:
           V_IPS(pi_e)  = (1/N) * sum_i [ w_i * r_i ]
           V_cIPS(pi_e) = (1/N) * sum_i [ min(w_i, M) * r_i ]
       - Unbiased when `pi_0 > 0` everywhere, BUT high variance when `pi_0(a_i|s_i)`
         is tiny (`1 / 0.001 = 1000`!). Clipping at `M` (e.g., 10) tames spikes.

   (c) Doubly Robust (DR — Industry Gold Standard):
           V_DR(pi_e) = (1/N) * sum_i [
                            sum_a pi_e(a | s_i) * r_hat(s_i, a)
                          + min(w_i, M) * ( r_i - r_hat(s_i, a_i) )
                        ]
       - Starts with the low-variance DM estimate `r_hat`, then uses IPS ONLY to
         correct the *residual error* `(r_i - r_hat)`.
       - **Doubly Robust magic:** accurate if EITHER `r_hat` OR `pi_0` is accurate!

3. CONSERVATIVE Q-LEARNING (CQL) EQUATIONS (OFFLINE RL WITHOUT HALLUCINATING)

   Standard Q-learning minimizes the Bellman TD error:
       y_t   = r_t + gamma * (1 - done_t) * max_{a' in avail} Q_target(s_{t+1}, a')
       L_TD  = 0.5 * mean( (Q(s_t, a_t) - y_t)^2 )

   THE OFFLINE FAILURE MODE:
     Because `max_{a'}` searches over ALL items (including items rarely seen in
     the static logs), a neural Q-network accidentally overestimates unseen items
     and learns a terrible policy!

   THE CQL FIX (Kumar et al., 2020):
     Add a **conservative regularizer** that pushes DOWN Q-values of all available
     items (`logsumexp`) and pushes UP Q-values of actions actually observed in `D`:
         L_CQL = alpha_cql * mean( logsumexp_{a' in avail} Q(s, a') - Q(s, a_logged) )
               + L_TD
     - `logsumexp(Q)` acts like a smooth `max_a Q(s, a)`: pulling it down makes
       the Q-network pessimistic about out-of-distribution actions!
     - Subtracting `Q(s, a_logged)` preserves accurate values for well-supported
       logged actions.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rl_recsys.baselines import BasePolicy
from rl_recsys.env import RecObs, RecSysEnv


@dataclass
class LoggedTransition:
    """One historical interaction row recorded by a production logging policy `pi_0`."""

    obs: RecObs
    pair_feats: np.ndarray        # (n_items, pair_feature_dim)
    available_mask: np.ndarray    # (n_items,)
    action: int
    reward: float
    next_pair_feats: np.ndarray   # (n_items, pair_feature_dim)
    next_available_mask: np.ndarray
    done: bool
    logging_propensity: float     # pi_0(action | obs)


def collect_logged_dataset(
    env: RecSysEnv,
    logging_policy: BasePolicy,
    n_episodes: int = 350,
    seed_offset: int = 20_000,
    epsilon_floor: float = 0.25,
    seed: int = 42,
) -> list[LoggedTransition]:
    """Collect a realistic logged bandit/session dataset with exact recorded propensities `pi_0`.

    `epsilon_floor` mixes uniform exploration into the logging policy so every
    item has strictly positive propensity (`pi_0(a|s) > 0`), which is required
    for valid Inverse Propensity Scoring (just like production exploration buckets!).
    """
    rng = np.random.default_rng(seed)
    dataset: list[LoggedTransition] = []

    for ep in range(n_episodes):
        obs = env.reset(seed=seed_offset + ep)
        done = False
        while not done:
            valid = np.flatnonzero(obs.available_mask)
            base_probs = logging_policy.action_probs(obs, env)
            # Mix with uniform exploration bucket for strict positivity
            unif = obs.available_mask.astype(np.float64) / len(valid)
            probs = (1.0 - epsilon_floor) * base_probs + epsilon_floor * unif
            probs = probs / probs.sum()

            action = int(rng.choice(env.n_items, p=probs))
            prop = float(probs[action])

            pf = env.build_pair_features(obs)
            next_obs, reward, done, _info = env.step(action)
            next_pf = env.build_pair_features(next_obs)

            dataset.append(
                LoggedTransition(
                    obs=obs,
                    pair_feats=pf,
                    available_mask=obs.available_mask.copy(),
                    action=action,
                    reward=reward,
                    next_pair_feats=next_pf,
                    next_available_mask=next_obs.available_mask.copy(),
                    done=done,
                    logging_propensity=prop,
                )
            )
            obs = next_obs

    return dataset


class _RewardModel(nn.Module):
    """Lightweight supervised reward estimator `r_hat(s, a)` used by Direct Method & Doubly Robust."""

    def __init__(self, pair_feature_dim: int, n_items: int, embed_dim: int = 8, hidden_dim: int = 48) -> None:
        super().__init__()
        self.item_emb = nn.Embedding(n_items, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(pair_feature_dim + embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, pair_feats: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        emb = self.item_emb(item_ids)
        return self.net(torch.cat([pair_feats, emb], dim=-1)).squeeze(-1)


def fit_reward_model(
    dataset: list[LoggedTransition],
    pair_feature_dim: int,
    n_items: int,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 3e-3,
    seed: int = 42,
) -> _RewardModel:
    """Train `r_hat(s, a)` strictly on historical logs `(s, a, r)`."""
    torch.manual_seed(seed)
    model = _RewardModel(pair_feature_dim, n_items)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    xs = torch.from_numpy(np.stack([t.pair_feats[t.action] for t in dataset]))
    acts = torch.tensor([t.action for t in dataset], dtype=torch.long)
    rs = torch.tensor([t.reward for t in dataset], dtype=torch.float32)

    n = len(dataset)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            preds = model(xs[idx], acts[idx])
            loss = F.mse_loss(preds, rs[idx])
            loss.backward()
            opt.step()

    model.eval()
    return model


@dataclass
class OPEReport:
    """Per-step expected reward estimates computed strictly from historical logs."""

    policy_name: str
    logged_mean_reward: float
    dm_estimate: float
    ips_estimate: float
    clipped_ips_estimate: float
    dr_estimate: float
    effective_sample_size: float


def evaluate_policy_off_policy(
    dataset: list[LoggedTransition],
    eval_policy: BasePolicy,
    env: RecSysEnv,
    reward_model: _RewardModel | None = None,
    clip_max: float = 10.0,
) -> OPEReport:
    """Estimate `eval_policy`'s per-step reward purely from historical logs via DM, IPS, cIPS, and DR."""
    if reward_model is None:
        reward_model = fit_reward_model(dataset, env.pair_feature_dim, env.n_items)

    all_ids = torch.arange(env.n_items, dtype=torch.long)
    dm_vals: list[float] = []
    ips_vals: list[float] = []
    cips_vals: list[float] = []
    dr_vals: list[float] = []
    weights: list[float] = []
    logged_rewards: list[float] = []

    reward_model.eval()
    for tr in dataset:
        pi_e = eval_policy.action_probs(tr.obs, env)  # (n_items,)
        pi_e_a = float(pi_e[tr.action])
        w_raw = pi_e_a / max(1e-8, tr.logging_propensity)
        w_clip = min(w_raw, clip_max)

        with torch.no_grad():
            pf_t = torch.from_numpy(tr.pair_feats)
            r_hat_all = reward_model(pf_t, all_ids).numpy().astype(np.float64)

        dm_i = float(np.dot(pi_e, r_hat_all))
        r_hat_a = float(r_hat_all[tr.action])
        dr_i = dm_i + w_clip * (tr.reward - r_hat_a)

        dm_vals.append(dm_i)
        ips_vals.append(w_raw * tr.reward)
        cips_vals.append(w_clip * tr.reward)
        dr_vals.append(dr_i)
        weights.append(w_clip)
        logged_rewards.append(tr.reward)

    w_arr = np.array(weights, dtype=np.float64)
    ess = float((w_arr.sum() ** 2) / max(1e-12, float(np.sum(w_arr**2))))

    return OPEReport(
        policy_name=eval_policy.name,
        logged_mean_reward=round(float(np.mean(logged_rewards)), 4),
        dm_estimate=round(float(np.mean(dm_vals)), 4),
        ips_estimate=round(float(np.mean(ips_vals)), 4),
        clipped_ips_estimate=round(float(np.mean(cips_vals)), 4),
        dr_estimate=round(float(np.mean(dr_vals)), 4),
        effective_sample_size=round(ess, 1),
    )


class _QNetwork(nn.Module):
    """Per-item Q-value network `Q_theta(s, a)` for Conservative Q-Learning."""

    def __init__(
        self,
        pair_feature_dim: int,
        n_items: int,
        embed_dim: int = 12,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.item_emb = nn.Embedding(n_items, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(pair_feature_dim + embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_all(self, pair_feats: torch.Tensor) -> torch.Tensor:
        """Compute `Q(s, a)` for all catalog items: `(B, n_items, d) -> (B, n_items)`."""
        B, N, _ = pair_feats.shape
        ids = torch.arange(N, device=pair_feats.device).unsqueeze(0).expand(B, N)
        emb = self.item_emb(ids)
        return self.net(torch.cat([pair_feats, emb], dim=-1)).squeeze(-1)


@dataclass
class CQLConfig:
    """Hyperparameters for Offline Conservative Q-Learning (Twin-Q CQL)."""

    gamma: float = 0.80
    cql_alpha: float = 0.25
    lr: float = 2e-3
    batch_size: int = 64
    epochs: int = 18
    target_tau: float = 0.05
    hidden_dim: int = 64
    softmax_temp: float = 0.35
    seed: int = 42


def cql_conservative_penalty(
    q_all: torch.Tensor,
    actions: torch.Tensor,
    available_mask: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute `mean( w * (logsumexp_{a' in avail} Q(s, a') - Q(s, a_logged)) )`."""
    masked_q = q_all.masked_fill(~available_mask, -1e9)
    lse = torch.logsumexp(masked_q, dim=-1)
    q_logged = q_all.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)
    per_row = lse - q_logged
    if weights is not None:
        return (weights * per_row).mean()
    return per_row.mean()


class CQLOfflineRecPolicy(BasePolicy):
    """Offline RL Recommender trained purely from static historical logs via Twin-Q CQL."""

    name = "offline_cql"

    def __init__(
        self,
        pair_feature_dim: int,
        n_items: int,
        cfg: CQLConfig | None = None,
    ) -> None:
        self.cfg = cfg or CQLConfig()
        torch.manual_seed(self.cfg.seed)
        # Twin Q-networks (clipped double-Q) prevent Bellman max-overestimation on noisy offline logs
        self.q_net = _QNetwork(pair_feature_dim, n_items, hidden_dim=self.cfg.hidden_dim)
        self.q_net_2 = _QNetwork(pair_feature_dim, n_items, hidden_dim=self.cfg.hidden_dim)
        self.target_net = deepcopy(self.q_net)
        self.target_net_2 = deepcopy(self.q_net_2)
        self.optimizer = torch.optim.Adam(
            list(self.q_net.parameters()) + list(self.q_net_2.parameters()),
            lr=self.cfg.lr,
            weight_decay=1e-4,
        )

    @torch.no_grad()
    def predict_q(self, obs: RecObs, env: RecSysEnv) -> np.ndarray:
        self.q_net.eval()
        self.q_net_2.eval()
        pf = torch.from_numpy(env.build_pair_features(obs)).unsqueeze(0)
        q1 = self.q_net.forward_all(pf)[0]
        q2 = self.q_net_2.forward_all(pf)[0]
        return torch.minimum(q1, q2).numpy().astype(np.float64)

    def select_action(self, obs: RecObs, env: RecSysEnv, greedy: bool = False) -> int:
        q = self.predict_q(obs, env)
        masked = np.where(obs.available_mask, q, -1e9)
        return int(np.argmax(masked))

    def action_probs(self, obs: RecObs, env: RecSysEnv) -> np.ndarray:
        """Smooth Boltzmann policy over Q-values (enables low-variance Off-Policy Evaluation)."""
        q = self.predict_q(obs, env)
        temp = max(1e-3, self.cfg.softmax_temp)
        logits = np.where(obs.available_mask, q / temp, -1e9)
        logits -= np.max(logits)
        exp_l = np.where(obs.available_mask, np.exp(logits), 0.0)
        return exp_l / max(1e-12, float(exp_l.sum()))

    def train_offline(
        self,
        dataset: list[LoggedTransition],
        verbose: bool = False,
        use_ipw: bool = False,
        ipw_clip: float = 4.0,
    ) -> list[dict[str, float]]:
        """Train Q-network strictly on static logged dataset `D` with ZERO online interaction.

        When `use_ipw=True` (recommended on heavily popularity-skewed production DBs),
        each row's TD loss is weighted by clipped inverse logging propensity so the
        over-represented popular items don't drown out quality long-tail items!
        """
        PF = torch.from_numpy(np.stack([t.pair_feats for t in dataset]))
        MASK = torch.from_numpy(np.stack([t.available_mask for t in dataset]))
        ACT = torch.tensor([t.action for t in dataset], dtype=torch.long)
        REW = torch.tensor([t.reward for t in dataset], dtype=torch.float32)
        NEXT_PF = torch.from_numpy(np.stack([t.next_pair_feats for t in dataset]))
        NEXT_MASK = torch.from_numpy(np.stack([t.next_available_mask for t in dataset]))
        DONE = torch.tensor([float(t.done) for t in dataset], dtype=torch.float32)

        if use_ipw:
            raw_w = np.array(
                [1.0 / max(1e-4, t.logging_propensity * PF.shape[1]) for t in dataset],
                dtype=np.float32,
            )
            raw_w = np.clip(raw_w, 0.25, ipw_clip)
            raw_w = raw_w / max(1e-6, float(raw_w.mean()))
            WEIGHTS = torch.from_numpy(raw_w)
        else:
            WEIGHTS = torch.ones(len(dataset), dtype=torch.float32)

        n = len(dataset)
        history: list[dict[str, float]] = []

        for epoch in range(1, self.cfg.epochs + 1):
            self.q_net.train()
            self.q_net_2.train()
            perm = torch.randperm(n)
            td_losses: list[float] = []
            cql_losses: list[float] = []

            for start in range(0, n, self.cfg.batch_size):
                idx = perm[start : start + self.cfg.batch_size]
                q1_all = self.q_net.forward_all(PF[idx])
                q2_all = self.q_net_2.forward_all(PF[idx])
                q1_a = q1_all.gather(dim=-1, index=ACT[idx].unsqueeze(-1)).squeeze(-1)
                q2_a = q2_all.gather(dim=-1, index=ACT[idx].unsqueeze(-1)).squeeze(-1)

                with torch.no_grad():
                    # Clipped Twin-Q Bellman target: min(Q1_target, Q2_target) tames offline overestimation
                    t1_next = self.target_net.forward_all(NEXT_PF[idx]).masked_fill(
                        ~NEXT_MASK[idx], -1e9
                    )
                    t2_next = self.target_net_2.forward_all(NEXT_PF[idx]).masked_fill(
                        ~NEXT_MASK[idx], -1e9
                    )
                    min_next_q = torch.minimum(t1_next, t2_next)
                    has_valid = NEXT_MASK[idx].any(dim=-1)
                    max_next_q = torch.where(
                        has_valid, min_next_q.max(dim=-1).values, torch.zeros_like(REW[idx])
                    )
                    target = REW[idx] + self.cfg.gamma * (1.0 - DONE[idx]) * max_next_q

                td_loss = 0.5 * (
                    (WEIGHTS[idx] * (q1_a - target).pow(2)).mean()
                    + (WEIGHTS[idx] * (q2_a - target).pow(2)).mean()
                )
                cql_pen = 0.5 * (
                    cql_conservative_penalty(q1_all, ACT[idx], MASK[idx])
                    + cql_conservative_penalty(q2_all, ACT[idx], MASK[idx])
                )
                loss = td_loss + self.cfg.cql_alpha * cql_pen

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.q_net.parameters()) + list(self.q_net_2.parameters()), 1.0
                )
                self.optimizer.step()

                # Soft Polyak target updates for both Q-networks
                with torch.no_grad():
                    for p, tp in zip(self.q_net.parameters(), self.target_net.parameters(), strict=True):
                        tp.data.mul_(1.0 - self.cfg.target_tau).add_(self.cfg.target_tau * p.data)
                    for p, tp in zip(
                        self.q_net_2.parameters(), self.target_net_2.parameters(), strict=True
                    ):
                        tp.data.mul_(1.0 - self.cfg.target_tau).add_(self.cfg.target_tau * p.data)

                td_losses.append(float(td_loss.item()))
                cql_losses.append(float(cql_pen.item()))

            rec = {
                "epoch": float(epoch),
                "td_loss": round(float(np.mean(td_losses)), 4),
                "cql_penalty": round(float(np.mean(cql_losses)), 4),
            }
            history.append(rec)
            if verbose and (epoch == 1 or epoch % 6 == 0 or epoch == self.cfg.epochs):
                print(
                    f"  cql epoch {epoch:>2d}/{self.cfg.epochs} | td_loss={rec['td_loss']:.4f} | "
                    f"cql_pen={rec['cql_penalty']:.4f}",
                    flush=True,
                )

        return history
