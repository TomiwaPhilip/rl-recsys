"""Stage 3: Long-Term Session RL — User-History GRU + PPO (Proximal Policy Optimization).

=============================================================================
TOP-TO-BOTTOM TEACHING GUIDE
=============================================================================

1. WHY GO BEYOND CONTEXTUAL BANDITS TO FULL RL (PPO)?
   A Contextual Bandit assumes discount factor `gamma = 0`: it only cares about
   the IMMEDIATE reward `r_t` right now.

   In a real user session, today's recommendation changes TOMORROW'S state:
     - Showing a great discovery item now replenishes patience and unlocks 5
       more steps of watch time or shopping later!
     - Over-serving one category now spikes fatigue and causes early CHURN.

   Full RL maximizes **discounted cumulative session return**:
       G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...
   where `gamma` (e.g., 0.95) tells the agent how far ahead to plan.

2. HOW ACTOR-CRITIC + PPO WORKS (INTUITION FIRST, THEN EQUATIONS)
   Our neural network (`SessionActorCritic`) reads BOTH:
     - The current observable state `s_t` (user profile + fatigue + patience)
     - A **GRU sequence encoder** over the user's recent item history `(a_0, ..., a_{t-1})`
   and outputs TWO heads:
     - **Actor** `pi(a | s_t)`: probability distribution over available items
     - **Critic** `V(s_t)`: predicted total future reward from state `s_t` onward

   EQUATIONS (unpacked symbol by symbol):

   (a) TD Error & Generalized Advantage Estimation (GAE):
           delta_t = r_t + gamma * (1 - done_t) * V(s_{t+1}) - V(s_t)
           A_t     = delta_t + (gamma * lam) * (1 - done_t) * A_{t+1}
           R_t     = A_t + V(s_t)
       - `delta_t` : "Surprise" at step t — did `r_t + future value` beat what
                     the Critic expected?
       - `A_t`     : Smoothed advantage across future steps (`lam = 0.95` blends
                     low-variance 1-step TD with low-bias full-episode Monte Carlo).
                     Positive `A_t` -> this recommendation was BETTER than average!
       - `R_t`     : Target value used to train the Critic via MSE loss.

   (b) PPO Clipped Surrogate Policy Objective:
           ratio_t = pi_new(a_t | s_t) / pi_old(a_t | s_t)
                   = exp( logp_new - logp_old )
           L_clip  = -mean( min( ratio_t * A_t,
                                 clip(ratio_t, 1 - eps, 1 + eps) * A_t ) )
       - `ratio_t` : How much more (or less) likely the updated policy makes action `a_t`.
       - `clip(..., 1-eps, 1+eps)` (with `eps = 0.2`): THE SAFETY RAIL!
         Prevents any single noisy batch from swinging policy probabilities too far
         in one update (which used to destabilize classic REINFORCE/Policy Gradient).

   (c) Total PPO Loss:
           L_total = L_clip + c_value * MSE(V(s_t), R_t) - c_ent * Entropy(pi)
       - `c_value`: trains the Critic to predict long-term session value accurately.
       - `c_ent`  : entropy bonus discourages premature overconfidence so the agent
                    keeps exploring promising items during training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from rl_recsys.baselines import BasePolicy
from rl_recsys.env import RecObs, RecSysEnv


def pad_history(recent_items: tuple[int, ...], max_hist_len: int = 8) -> np.ndarray:
    """Encode recent item IDs into a fixed-length array (1-indexed; 0 = empty pad)."""
    tail = recent_items[-max_hist_len:]
    arr = np.zeros(max_hist_len, dtype=np.int64)
    if tail:
        # Shift IDs by +1 so 0 is strictly reserved for padding
        arr[-len(tail) :] = [i + 1 for i in tail]
    return arr


def compute_gae(
    rewards: list[float],
    values: list[float],
    dones: list[bool],
    last_value: float = 0.0,
    gamma: float = 0.95,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimates `A_t` and Critic return targets `R_t`."""
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        next_val = last_value if t == T - 1 else values[t + 1]
        not_done = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * not_done * next_val - values[t]
        gae = delta + gamma * gae_lambda * not_done * gae
        advantages[t] = gae
    returns = advantages + np.array(values, dtype=np.float32)
    return advantages, returns


class SessionActorCritic(nn.Module):
    """GRU-backed Session Encoder + Candidate-Conditioned Actor + Value Critic."""

    def __init__(
        self,
        state_dim: int,
        pair_feature_dim: int,
        n_items: int,
        embed_dim: int = 16,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.n_items = n_items
        # Index 0 is padding for empty history slots; items occupy 1..n_items
        self.item_emb = nn.Embedding(n_items + 1, embed_dim, padding_idx=0)
        self.history_gru = nn.GRU(embed_dim, hidden_dim // 2, batch_first=True)

        session_in = state_dim + hidden_dim // 2
        self.session_net = nn.Sequential(
            nn.Linear(session_in, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        # Critic head: predicts scalar expected future session return V(s_t)
        self.value_head = nn.Linear(hidden_dim, 1)

        # Actor scorer: combines session summary + item embedding + pair features -> logit per item
        self.item_proj = nn.Sequential(
            nn.Linear(pair_feature_dim + embed_dim, hidden_dim),
            nn.Tanh(),
        )
        self.logit_scale = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        state: torch.Tensor,
        history_ids: torch.Tensor,
        pair_feats: torch.Tensor,
        available_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute masked item logits `(B, n_items)` and state values `(B,)`."""
        B, N, _ = pair_feats.shape

        # 1. Encode chronological session item history with GRU
        hist_emb = self.item_emb(history_ids)  # (B, H, E)
        _, h_n = self.history_gru(hist_emb)  # (1, B, hidden/2)
        h_hist = h_n.squeeze(0)  # (B, hidden/2)

        # 2. Fuse current state + session trajectory summary
        z = self.session_net(torch.cat([state, h_hist], dim=-1))  # (B, hidden)
        value = self.value_head(z).squeeze(-1)  # (B,)

        # 3. Score every catalog item conditioned on both session representation `z` and item features
        all_item_ids = torch.arange(1, N + 1, device=state.device).unsqueeze(0).expand(B, N)
        cand_emb = self.item_emb(all_item_ids)  # (B, N, E)
        item_repr = self.item_proj(torch.cat([pair_feats, cand_emb], dim=-1))  # (B, N, hidden)

        # Multiplicative interaction + residual lets the actor match user-session state to item traits
        fused = item_repr * z.unsqueeze(1) + item_repr
        logits = self.logit_scale(fused).squeeze(-1)  # (B, N)

        # Mask out already-recommended items so they have exactly 0 probability
        masked_logits = logits.masked_fill(~available_mask, -1e9)
        return masked_logits, value


@dataclass
class PPOConfig:
    """Hyperparameters for training our Session-GRU PPO RecSys agent."""

    gamma: float = 0.95
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-3
    value_coef: float = 0.5
    entropy_coef: float = 0.02
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 64
    episodes_per_update: int = 16
    total_updates: int = 45
    max_hist_len: int = 8
    hidden_dim: int = 64
    seed: int = 42


class PPORecPolicy(BasePolicy):
    """Long-term session-aware Recommender trained via PPO + GAE."""

    name = "ppo_session"

    def __init__(
        self,
        state_dim: int,
        pair_feature_dim: int,
        n_items: int,
        cfg: PPOConfig | None = None,
    ) -> None:
        self.cfg = cfg or PPOConfig()
        torch.manual_seed(self.cfg.seed)
        self.net = SessionActorCritic(
            state_dim=state_dim,
            pair_feature_dim=pair_feature_dim,
            n_items=n_items,
            hidden_dim=self.cfg.hidden_dim,
        )
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)

    def _obs_to_tensors(
        self, obs: RecObs, env: RecSysEnv
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = torch.from_numpy(env.encode_state(obs)).unsqueeze(0)
        h = torch.from_numpy(pad_history(obs.recent_items, self.cfg.max_hist_len)).unsqueeze(0)
        pf = torch.from_numpy(env.build_pair_features(obs)).unsqueeze(0)
        mask = torch.from_numpy(obs.available_mask).unsqueeze(0)
        return s, h, pf, mask

    @torch.no_grad()
    def select_action(self, obs: RecObs, env: RecSysEnv, greedy: bool = False) -> int:
        self.net.eval()
        s, h, pf, mask = self._obs_to_tensors(obs, env)
        logits, _ = self.net(s, h, pf, mask)
        if greedy:
            return int(torch.argmax(logits[0]).item())
        dist = Categorical(logits=logits[0])
        return int(dist.sample().item())

    @torch.no_grad()
    def action_probs(self, obs: RecObs, env: RecSysEnv) -> np.ndarray:
        self.net.eval()
        s, h, pf, mask = self._obs_to_tensors(obs, env)
        logits, _ = self.net(s, h, pf, mask)
        probs = F.softmax(logits[0], dim=-1).numpy().astype(np.float64)
        return probs

    def train_on_env(
        self,
        env: RecSysEnv,
        total_updates: int | None = None,
        verbose: bool = False,
    ) -> list[dict[str, float]]:
        """Collect on-policy user sessions and run clipped PPO updates."""
        updates = total_updates if total_updates is not None else self.cfg.total_updates
        history: list[dict[str, float]] = []
        rng = np.random.default_rng(self.cfg.seed)

        for upd in range(1, updates + 1):
            states_buf: list[np.ndarray] = []
            hists_buf: list[np.ndarray] = []
            pfeats_buf: list[np.ndarray] = []
            masks_buf: list[np.ndarray] = []
            actions_buf: list[int] = []
            logps_buf: list[float] = []
            advs_all: list[np.ndarray] = []
            rets_all: list[np.ndarray] = []
            ep_returns: list[float] = []
            ep_lengths: list[int] = []

            self.net.eval()
            for ep in range(self.cfg.episodes_per_update):
                obs = env.reset(seed=int(rng.integers(0, 1_000_000)))
                ep_rewards: list[float] = []
                ep_values: list[float] = []
                ep_dones: list[bool] = []
                done = False

                while not done:
                    s_np = env.encode_state(obs)
                    h_np = pad_history(obs.recent_items, self.cfg.max_hist_len)
                    pf_np = env.build_pair_features(obs)
                    m_np = obs.available_mask.copy()

                    with torch.no_grad():
                        logits, val = self.net(
                            torch.from_numpy(s_np).unsqueeze(0),
                            torch.from_numpy(h_np).unsqueeze(0),
                            torch.from_numpy(pf_np).unsqueeze(0),
                            torch.from_numpy(m_np).unsqueeze(0),
                        )
                        dist = Categorical(logits=logits[0])
                        act_t = dist.sample()
                        logp = float(dist.log_prob(act_t).item())
                        action = int(act_t.item())

                    next_obs, reward, done, _info = env.step(action)

                    states_buf.append(s_np)
                    hists_buf.append(h_np)
                    pfeats_buf.append(pf_np)
                    masks_buf.append(m_np)
                    actions_buf.append(action)
                    logps_buf.append(logp)
                    ep_rewards.append(reward)
                    ep_values.append(float(val.item()))
                    ep_dones.append(done)
                    obs = next_obs

                adv, ret = compute_gae(
                    ep_rewards,
                    ep_values,
                    ep_dones,
                    last_value=0.0,
                    gamma=self.cfg.gamma,
                    gae_lambda=self.cfg.gae_lambda,
                )
                advs_all.append(adv)
                rets_all.append(ret)
                ep_returns.append(float(sum(ep_rewards)))
                ep_lengths.append(len(ep_rewards))

            # Stack collected batch tensors
            S = torch.from_numpy(np.stack(states_buf))
            H = torch.from_numpy(np.stack(hists_buf))
            PF = torch.from_numpy(np.stack(pfeats_buf))
            M = torch.from_numpy(np.stack(masks_buf))
            A = torch.tensor(actions_buf, dtype=torch.long)
            OLD_LP = torch.tensor(logps_buf, dtype=torch.float32)
            ADV = torch.from_numpy(np.concatenate(advs_all))
            RET = torch.from_numpy(np.concatenate(rets_all))

            # Normalize advantages across the batch for smooth gradients
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)

            self.net.train()
            N_steps = S.size(0)
            last_policy_loss = 0.0
            last_value_loss = 0.0
            last_entropy = 0.0

            for _ in range(self.cfg.ppo_epochs):
                perm = torch.randperm(N_steps)
                for start in range(0, N_steps, self.cfg.minibatch_size):
                    idx = perm[start : start + self.cfg.minibatch_size]
                    logits, values = self.net(S[idx], H[idx], PF[idx], M[idx])
                    dist = Categorical(logits=logits)
                    new_lp = dist.log_prob(A[idx])
                    entropy = dist.entropy().mean()

                    # PPO Clipped Surrogate Objective
                    ratio = torch.exp(new_lp - OLD_LP[idx])
                    surr1 = ratio * ADV[idx]
                    surr2 = (
                        torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps)
                        * ADV[idx]
                    )
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = F.mse_loss(values, RET[idx])
                    loss = (
                        policy_loss
                        + self.cfg.value_coef * value_loss
                        - self.cfg.entropy_coef * entropy
                    )

                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()

                    last_policy_loss = float(policy_loss.item())
                    last_value_loss = float(value_loss.item())
                    last_entropy = float(entropy.item())

            rec = {
                "update": float(upd),
                "mean_return": round(float(np.mean(ep_returns)), 3),
                "mean_len": round(float(np.mean(ep_lengths)), 2),
                "policy_loss": round(last_policy_loss, 4),
                "value_loss": round(last_value_loss, 4),
                "entropy": round(last_entropy, 3),
            }
            history.append(rec)
            if verbose and (upd == 1 or upd % 10 == 0 or upd == updates):
                print(
                    f"  ppo upd {upd:>3d}/{updates} | return={rec['mean_return']:6.2f} | "
                    f"len={rec['mean_len']:4.1f} | v_loss={rec['value_loss']:5.2f} | "
                    f"ent={rec['entropy']:.2f}",
                    flush=True,
                )

        return history
