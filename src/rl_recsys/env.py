"""Stage 1: General-Purpose RL Recommendation Environment (Content Feed & E-commerce).

=============================================================================
TOP-TO-BOTTOM TEACHING GUIDE
=============================================================================

1. WHY DO WE NEED A SIMULATOR?
   In Reinforcement Learning, an agent learns by interacting with an environment:
       Observe user/session state (s_t) -> Recommend item (a_t) -> Observe
       click/purchase/watch-time reward (r_t) & next state (s_{t+1}).

   If you evaluate a recommender only on static 1-step click accuracy, you miss
   the 4 dynamics that make real RecSys hard:
     - Fatigue / Saturation: repeating the same category kills engagement.
     - Clickbait / Low-Margin Traps: high click-rate items that hurt retention
       or profit.
     - Session Churn: bad or repetitive recommendations make the user leave early!
     - Cold-Start Items: brand-new items arrive with 0 historical clicks.

2. HOW DOES THIS GENERAL-PURPOSE ENVIRONMENT WORK?
   One unified MDP (`RecSysEnv`) supports TWO commercial modes via `mode`:
     - mode="feed"      (YouTube / TikTok / Spotify / News):
                        Optimizes long-term watch time & discovery while avoiding
                        topic boredom and clickbait churn.
     - mode="ecommerce" (Amazon / Marketplace / Storefront):
                        Optimizes cumulative session profit margin & multi-category
                        basket conversion while avoiding low-margin click traps.

3. THE CORE EQUATIONS (UNPACKED SYMBOL BY SYMBOL)

   (a) User-Item Affinity (how well item `i` matches user `u`):
           affinity(u, i) = (u · v_i) + q_i - beta_f * f_t[c_i] + novel(c_i)
       - u        : user's hidden true taste vector (length `latent_dim`)
       - v_i      : item i's true attribute vector (dot product `u · v_i` measures match)
       - q_i      : item i's intrinsic quality
       - f_t[c_i] : how fatigued/saturated the user currently is with item i's category c_i
       - beta_f   : fatigue penalty weight (bigger = faster boredom)
       - novel    : small bonus if user hasn't seen category c_i yet this session

   (b) Click Probability (sigmoid squashes any real number into (0, 1)):
           P(click | s_t, i) = sigmoid( 2.2 * affinity(u, i) + clickbait_i - bias )
       Notice `clickbait_i`! A clickbait item (in feed) or cheap loss-leader (in
       ecommerce) artificially inflates P(click), tricking greedy CTR models!

   (c) Session Reward r_t (what the business ACTUALLY cares about):
       - In "feed":      if clicked, watch_time = max(0, satisfaction - clickbait_penalty)
                         plus discovery bonus; 0 if skipped.
       - In "ecommerce": if clicked AND converted, reward = item_margin (dollars of profit),
                         plus a tiny 0.05 browse credit on click-without-buy.

   (d) Fatigue & Patience (Session Retention / Churn Dynamics):
           f_{t+1}[c] = decay * f_t[c] + increment * 1[c == c_i]
           patience_{t+1} = patience_t + delta_patience(click, satisfaction, clickbait)
       When patience <= 0 (or step == max_steps), the user CHURNS (done = True)!
       Because future rewards stop after churn, maximizing cumulative return
           G_0 = sum_{t=0}^{T-1} gamma^t * r_t
       forces an RL agent to keep users happy, curious, and returning!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

DomainMode = Literal["feed", "ecommerce"]


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    """Numerically stable logistic sigmoid `1 / (1 + exp(-x))`."""
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass(frozen=True)
class EnvConfig:
    """Configuration for the general-purpose RecSys simulator."""

    mode: DomainMode = "feed"
    n_items: int = 40
    n_categories: int = 6
    latent_dim: int = 8
    max_steps: int = 20
    initial_patience: float = 4.0
    fatigue_increment: float = 0.45
    fatigue_decay: float = 0.80
    fatigue_penalty: float = 1.6
    novelty_bonus: float = 0.25
    obs_noise_std: float = 0.12
    seed: int = 42


@dataclass
class RecObs:
    """Observable state handed to any Recommender / RL agent at step `t`."""

    user_obs: np.ndarray          # (latent_dim,) noisy observable user profile
    category_fatigue: np.ndarray  # (n_categories,) current category exposure in [0, 1]
    session_stats: np.ndarray     # (4,) [step_frac, patience_frac, last_reward, avg_reward]
    available_mask: np.ndarray    # (n_items,) bool mask of items not yet shown this session
    recent_items: tuple[int, ...] # chronological item IDs recommended so far in this session
    step: int


@dataclass
class StepInfo:
    """Rich diagnostics returned after each recommendation step."""

    clicked: bool
    converted: bool
    is_trap_item: bool
    is_cold_start_item: bool
    category: int
    patience_remaining: float
    churned: bool
    true_click_prob: float


class ItemCatalog:
    """Catalog of recommendable items (content pieces or e-commerce SKUs)."""

    def __init__(self, cfg: EnvConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.n_items = cfg.n_items
        self.n_categories = cfg.n_categories
        self.latent_dim = cfg.latent_dim

        # Each category has a prototype direction in latent taste space so items in the
        # same category share semantic similarity (just like real embeddings).
        cat_centers = rng.normal(0.0, 1.0, size=(cfg.n_categories, cfg.latent_dim))
        cat_centers /= np.linalg.norm(cat_centers, axis=1, keepdims=True) + 1e-8
        self.cat_centers = cat_centers.astype(np.float32)

        self.categories = np.arange(cfg.n_items) % cfg.n_categories
        self.true_vecs = np.zeros((cfg.n_items, cfg.latent_dim), dtype=np.float32)
        self.quality = np.zeros(cfg.n_items, dtype=np.float32)
        self.clickbait_boost = np.zeros(cfg.n_items, dtype=np.float32)
        self.margin = np.ones(cfg.n_items, dtype=np.float32)
        self.is_trap = np.zeros(cfg.n_items, dtype=bool)
        self.is_cold_start = np.zeros(cfg.n_items, dtype=bool)

        for i in range(cfg.n_items):
            c = int(self.categories[i])
            vec = self.cat_centers[c] + rng.normal(0.0, 0.35, size=cfg.latent_dim)
            vec /= np.linalg.norm(vec) + 1e-8
            self.true_vecs[i] = vec.astype(np.float32)
            self.quality[i] = float(rng.uniform(0.1, 0.9))

            if cfg.mode == "feed":
                # ~20% of feed items are clickbait traps: high click allure, poor true quality!
                if i % 5 == 0:
                    self.is_trap[i] = True
                    self.clickbait_boost[i] = 1.35
                    self.quality[i] = 0.15
                self.margin[i] = 1.0
            else:
                # E-commerce: margins vary widely ($0.25 to $2.40 normalized).
                # ~20% are cheap loss-leader click-traps: high clicks, tiny margin!
                if i % 5 == 0:
                    self.is_trap[i] = True
                    self.clickbait_boost[i] = 1.15
                    self.margin[i] = 0.25
                    self.quality[i] = 0.30
                else:
                    self.margin[i] = float(rng.uniform(0.8, 2.4))

        # Observable item feature matrix (what the recommender can actually read):
        # [latent_vec (d), category_onehot (C), visible_margin_or_length (1), cold_start_flag (1)]
        # Notice: `clickbait_boost` and hidden `quality` are NOT directly given — agents must
        # learn from interaction rewards which items truly satisfy users!
        self.obs_item_features = self._build_obs_features()

    def _build_obs_features(self) -> np.ndarray:
        n = self.n_items
        cat_oh = np.eye(self.n_categories, dtype=np.float32)[self.categories]
        margin_col = (self.margin / 2.5).reshape(n, 1).astype(np.float32)
        cold_col = self.is_cold_start.astype(np.float32).reshape(n, 1)
        return np.concatenate([self.true_vecs, cat_oh, margin_col, cold_col], axis=1)

    @property
    def item_feature_dim(self) -> int:
        return int(self.obs_item_features.shape[1])

    def inject_cold_start_items(self, indices: list[int], rng: np.random.Generator) -> None:
        """Replace selected catalog slots with fresh, high-value cold-start items.

        Simulates a real-world catalog launch (new viral creators or new high-margin
        product drops) that have ZERO historical interactions in old models.
        """
        for i in indices:
            c = int(self.categories[i])
            vec = self.cat_centers[c] + rng.normal(0.0, 0.25, size=self.latent_dim)
            vec /= np.linalg.norm(vec) + 1e-8
            self.true_vecs[i] = vec.astype(np.float32)
            self.quality[i] = 1.05  # High true quality — worth discovering!
            self.clickbait_boost[i] = 0.0
            self.is_trap[i] = False
            self.is_cold_start[i] = True
            self.margin[i] = 2.4 if self.cfg.mode == "ecommerce" else 1.35
        self.obs_item_features = self._build_obs_features()


class RecSysEnv:
    """General-purpose session-based Recommendation Environment (`feed` or `ecommerce`)."""

    def __init__(self, cfg: EnvConfig | None = None) -> None:
        self.cfg = cfg or EnvConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.catalog = ItemCatalog(self.cfg, self.rng)

        # Episode state (populated by `reset()`)
        self._user_true = np.zeros(self.cfg.latent_dim, dtype=np.float32)
        self._user_obs = np.zeros(self.cfg.latent_dim, dtype=np.float32)
        self._fatigue = np.zeros(self.cfg.n_categories, dtype=np.float32)
        self._seen_categories: set[int] = set()
        self._available = np.ones(self.cfg.n_items, dtype=bool)
        self._recent_items: list[int] = []
        self._patience = self.cfg.initial_patience
        self._step = 0
        self._last_reward = 0.0
        self._total_reward = 0.0

    @property
    def n_items(self) -> int:
        return self.cfg.n_items

    @property
    def n_categories(self) -> int:
        return self.cfg.n_categories

    @property
    def state_dim(self) -> int:
        """Dimension of flat session state vector `(user_obs, fatigue, session_stats)`."""
        return self.cfg.latent_dim + self.cfg.n_categories + 4

    @property
    def pair_feature_dim(self) -> int:
        """Dimension of `(state, item)` interaction features for contextual bandits & Q-nets."""
        # [dot_product, item_category_fatigue, item_is_unseen_cat, margin_proxy, cold_flag,
        #  user_obs (d), item_vec (d), elementwise user_obs*item_vec (d), session_stats (4)]
        return 5 + 3 * self.cfg.latent_dim + 4

    def reset(self, seed: int | None = None) -> RecObs:
        """Start a brand-new user session with a freshly sampled latent taste vector."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Sample a user whose taste is a blend of 2 favorite categories + personal nuance
        fav_cats = self.rng.choice(self.cfg.n_categories, size=2, replace=False)
        weights = np.array([0.7, 0.3], dtype=np.float32)
        u = (
            weights[0] * self.catalog.cat_centers[fav_cats[0]]
            + weights[1] * self.catalog.cat_centers[fav_cats[1]]
            + self.rng.normal(0.0, 0.2, size=self.cfg.latent_dim)
        )
        u /= np.linalg.norm(u) + 1e-8
        self._user_true = u.astype(np.float32)

        # Observable user profile is slightly noisy (real systems never see exact true tastes)
        u_obs = self._user_true + self.rng.normal(
            0.0, self.cfg.obs_noise_std, size=self.cfg.latent_dim
        )
        u_obs /= np.linalg.norm(u_obs) + 1e-8
        self._user_obs = u_obs.astype(np.float32)

        self._fatigue = np.zeros(self.cfg.n_categories, dtype=np.float32)
        self._seen_categories = set()
        self._available = np.ones(self.cfg.n_items, dtype=bool)
        self._recent_items = []
        self._patience = float(self.cfg.initial_patience)
        self._step = 0
        self._last_reward = 0.0
        self._total_reward = 0.0
        return self._make_obs()

    def _make_obs(self) -> RecObs:
        avg_r = self._total_reward / max(1, self._step)
        stats = np.array(
            [
                self._step / max(1, self.cfg.max_steps),
                np.clip(self._patience / max(1e-6, self.cfg.initial_patience), 0.0, 1.5),
                self._last_reward,
                avg_r,
            ],
            dtype=np.float32,
        )
        return RecObs(
            user_obs=self._user_obs.copy(),
            category_fatigue=self._fatigue.copy(),
            session_stats=stats,
            available_mask=self._available.copy(),
            recent_items=tuple(self._recent_items),
            step=self._step,
        )

    def encode_state(self, obs: RecObs) -> np.ndarray:
        """Flatten `RecObs` into a 1D float32 state vector `s_t`."""
        return np.concatenate([obs.user_obs, obs.category_fatigue, obs.session_stats]).astype(
            np.float32
        )

    def build_pair_features(self, obs: RecObs) -> np.ndarray:
        """Build feature matrix `(n_items, pair_feature_dim)` for all items at state `obs`."""
        n = self.n_items
        u = obs.user_obs  # (d,)
        vecs = self.catalog.true_vecs  # (n, d)
        cats = self.catalog.categories

        dots = (vecs @ u).reshape(n, 1)  # predicted user-item cosine similarity
        item_fatigue = obs.category_fatigue[cats].reshape(n, 1)
        unseen_cat = np.array(
            [0.0 if int(c) in self._seen_categories else 1.0 for c in cats], dtype=np.float32
        ).reshape(n, 1)
        margin_col = (self.catalog.margin / 2.5).reshape(n, 1).astype(np.float32)
        cold_col = self.catalog.is_cold_start.astype(np.float32).reshape(n, 1)

        u_tile = np.broadcast_to(u, (n, self.cfg.latent_dim))
        elem_prod = u_tile * vecs
        stats_tile = np.broadcast_to(obs.session_stats, (n, 4))

        return np.concatenate(
            [dots, item_fatigue, unseen_cat, margin_col, cold_col, u_tile, vecs, elem_prod, stats_tile],
            axis=1,
        ).astype(np.float32)

    def step(self, action: int) -> tuple[RecObs, float, bool, StepInfo]:
        """Recommend item `action` and simulate user click, satisfaction/conversion, and churn."""
        if not (0 <= action < self.n_items):
            raise ValueError(f"Invalid item action {action}; expected 0..{self.n_items - 1}")
        if not self._available[action]:
            raise ValueError(f"Item {action} was already recommended in this session.")

        cat = int(self.catalog.categories[action])
        vec = self.catalog.true_vecs[action]
        qual = float(self.catalog.quality[action])
        cb_boost = float(self.catalog.clickbait_boost[action])
        is_trap = bool(self.catalog.is_trap[action])
        is_cold = bool(self.catalog.is_cold_start[action])
        margin = float(self.catalog.margin[action])

        # 1. Affinity = true taste match + quality - category fatigue + novelty
        match = float(np.dot(self._user_true, vec))
        fatigue_val = float(self._fatigue[cat])
        is_novel_cat = cat not in self._seen_categories
        novelty = self.cfg.novelty_bonus if is_novel_cat else 0.0
        affinity = match + 0.6 * qual - self.cfg.fatigue_penalty * fatigue_val + novelty

        # 2. Click probability (clickbait / loss-leader inflates clicks!)
        click_logit = 2.2 * affinity + cb_boost - 0.35
        click_prob = float(sigmoid(click_logit))
        clicked = bool(self.rng.random() < click_prob)

        # 3. Realized business reward & patience change
        converted = False
        reward = 0.0

        if self.cfg.mode == "feed":
            if clicked:
                if is_trap:
                    # Clickbait: user clicked, immediately felt tricked -> low watch time & big churn hit!
                    reward = 0.15
                    self._patience -= 1.35
                else:
                    # Genuine watch time: scales with affinity, quality, and discovery novelty
                    watch_time = max(0.2, 0.7 + 1.1 * match + 0.9 * qual - 0.8 * fatigue_val)
                    reward = float(watch_time + (0.35 if is_novel_cat and match > 0.1 else 0.0))
                    # Rewarding content restores patience (capped slightly above initial)
                    self._patience = min(
                        self.cfg.initial_patience * 1.25,
                        self._patience + (0.45 if reward >= 1.1 else -0.35),
                    )
            else:
                # Skipped item drains patience (repeating a fatigued category drains even faster)
                self._patience -= 0.75 + 0.45 * fatigue_val
        else:
            # E-commerce mode: click -> evaluate purchase conversion -> earn profit margin!
            if clicked:
                conv_logit = 1.6 * affinity + 0.4 * qual - (0.9 if is_trap else 0.2)
                conv_prob = float(sigmoid(conv_logit))
                converted = bool(self.rng.random() < conv_prob)
                if converted:
                    reward = float(margin + (0.25 if is_novel_cat else 0.0))
                    # Satisfying purchase keeps shopper exploring; cheap trap item disappoints
                    self._patience = min(
                        self.cfg.initial_patience * 1.25,
                        self._patience + (-0.95 if is_trap else 0.50),
                    )
                else:
                    # Clicked but didn't buy: tiny browse signal
                    reward = 0.05
                    self._patience -= 0.85 if is_trap else 0.40
            else:
                self._patience -= 0.75 + 0.50 * fatigue_val

        # 4. Update fatigue, seen categories, and session counters
        self._fatigue = np.clip(self._fatigue * self.cfg.fatigue_decay, 0.0, 1.5)
        self._fatigue[cat] = min(1.5, float(self._fatigue[cat]) + self.cfg.fatigue_increment)
        self._seen_categories.add(cat)
        self._available[action] = False
        self._recent_items.append(action)
        self._step += 1
        self._last_reward = reward
        self._total_reward += reward

        churned = self._patience <= 0.0
        done = churned or (self._step >= self.cfg.max_steps) or (not self._available.any())

        info = StepInfo(
            clicked=clicked,
            converted=converted,
            is_trap_item=is_trap,
            is_cold_start_item=is_cold,
            category=cat,
            patience_remaining=max(0.0, self._patience),
            churned=churned,
            true_click_prob=click_prob,
        )
        return self._make_obs(), reward, done, info
