"""Stage 5: Production Two-Stage Retrieval + RL Reranker Architecture & FastAPI Service.

=============================================================================
TOP-TO-BOTTOM TEACHING GUIDE
=============================================================================

1. WHY DOES EVERY REAL-WORLD RECSYS USE A TWO-STAGE FUNNEL?
   In our simulator we have 40 items. In real production systems (YouTube,
   TikTok, Amazon, Spotify) you have 1,000,000+ items!
   Running a neural RL reranker (GRU + PPO or CQL) across 1,000,000 items on
   every request would take seconds and blow your latency SLA (< 50 ms).

   Industry solves this with a **Two-Stage Funnel**:

     [ Full Catalog (N items) ]
                 |
                 v   Stage A: Fast Vector Retrieval (< 2 ms)
                     Cosine similarity `u_obs · v_i` + small exploration slots
                 |
     [ Top-K Candidates (K << N, e.g., K=12) ]
                 |
                 v   Stage B: RL Policy Reranker (< 5 ms)
                     Scores ONLY those K candidates using fatigue, novelty,
                     session history (PPO), uncertainty (LinUCB), or
                     pessimistic Q-values (CQL) -> returns ranked Top-M slate!

2. HOW THE TWO-STAGE ENGINE CONNECTS TO ALL STAGES YOU BUILT
   `TwoStageRecommender` wraps ANY `BasePolicy` (`LinUCB`, `NeuralTS`, `PPO`,
   `CQL`, or `SupervisedCTR`) behind a realistic retrieval + rerank funnel,
   logs per-request latency in milliseconds, and exposes a ready-to-run
   FastAPI service (`create_app()`) with `/recommend`, `/feedback`, and `/health`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rl_recsys.baselines import BasePolicy
from rl_recsys.env import EnvConfig, RecObs, RecSysEnv


@dataclass
class RankedItem:
    """One ranked item returned by the Two-Stage RL Recommender."""

    item_id: int
    category: int
    score: float
    retrieval_similarity: float
    margin: float
    is_cold_start: bool


@dataclass
class RecommendationResult:
    """Full structured response including candidates retrieved, final slate, and latency."""

    policy_name: str
    mode: str
    candidates_retrieved: list[int]
    ranked_slate: list[RankedItem]
    latency_ms: float


class TwoStageRecommender:
    """Production-style Stage-A Vector Retriever -> Stage-B RL Policy Reranker."""

    def __init__(
        self,
        env: RecSysEnv,
        reranker_policy: BasePolicy,
        retrieval_k: int = 12,
        exploration_slots: int = 2,
        seed: int = 42,
    ) -> None:
        self.env = env
        self.policy = reranker_policy
        self.retrieval_k = retrieval_k
        self.exploration_slots = exploration_slots
        self.rng = np.random.default_rng(seed)

    def retrieve_candidates(self, obs: RecObs) -> tuple[list[int], np.ndarray]:
        """Stage A: Fast dot-product retrieval + reserved exploration slots for cold-start items."""
        valid = np.flatnonzero(obs.available_mask)
        sims = self.env.catalog.true_vecs @ obs.user_obs  # (n_items,)
        if len(valid) <= self.retrieval_k:
            ordered = valid[np.argsort(-sims[valid])]
            return [int(i) for i in ordered], sims

        n_exploit = max(1, self.retrieval_k - self.exploration_slots)
        valid_sorted = valid[np.argsort(-sims[valid])]
        top_exploit = [int(i) for i in valid_sorted[:n_exploit]]

        # Reserve exploration slots (prioritizing newly launched cold-start items!)
        remaining = [int(i) for i in valid_sorted[n_exploit:]]
        cold_rem = [i for i in remaining if self.env.catalog.is_cold_start[i]]
        other_rem = [i for i in remaining if not self.env.catalog.is_cold_start[i]]
        self.rng.shuffle(cold_rem)
        self.rng.shuffle(other_rem)
        explore_pool = (cold_rem + other_rem)[: self.retrieval_k - len(top_exploit)]

        return top_exploit + explore_pool, sims

    def recommend(self, obs: RecObs, top_m: int = 5) -> RecommendationResult:
        """Run Stage A retrieval then Stage B RL reranking and return Top-M ranked items."""
        t0 = time.perf_counter()
        cand_ids, sims = self.retrieve_candidates(obs)

        # Restrict policy mask ONLY to retrieved Stage-A candidates
        restricted_mask = np.zeros(self.env.n_items, dtype=bool)
        restricted_mask[cand_ids] = True
        sub_obs = RecObs(
            user_obs=obs.user_obs,
            category_fatigue=obs.category_fatigue,
            session_stats=obs.session_stats,
            available_mask=restricted_mask,
            recent_items=obs.recent_items,
            step=obs.step,
        )

        # Score retrieved candidates using the plugged-in RL policy's distribution
        probs = self.policy.action_probs(sub_obs, self.env)
        ranked_ids = sorted(cand_ids, key=lambda i: float(probs[i]), reverse=True)[:top_m]

        slate = [
            RankedItem(
                item_id=i,
                category=int(self.env.catalog.categories[i]),
                score=round(float(probs[i]), 5),
                retrieval_similarity=round(float(sims[i]), 4),
                margin=round(float(self.env.catalog.margin[i]), 2),
                is_cold_start=bool(self.env.catalog.is_cold_start[i]),
            )
            for i in ranked_ids
        ]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RecommendationResult(
            policy_name=self.policy.name,
            mode=self.env.cfg.mode,
            candidates_retrieved=cand_ids,
            ranked_slate=slate,
            latency_ms=latency_ms,
        )


# ---------------------------------------------------------------------------
# FastAPI Microservice Wrapper (drop-in pattern for real backend integration)
# ---------------------------------------------------------------------------


class RecommendRequest(BaseModel):
    user_vector: list[float] = Field(..., description="Normalized user taste embedding.")
    category_fatigue: list[float] | None = None
    seen_items: list[int] = Field(default_factory=list)
    top_m: int = Field(default=5, ge=1, le=20)


class FeedbackRequest(BaseModel):
    user_vector: list[float]
    item_id: int
    reward: float
    clicked: bool = True
    converted: bool = False
    category_fatigue: list[float] | None = None
    seen_items: list[int] = Field(default_factory=list)


def create_app(recommender: TwoStageRecommender | None = None) -> FastAPI:
    """Create a FastAPI service exposing `/health`, `/recommend`, and online `/feedback`."""
    if recommender is None:
        from rl_recsys.bandits import LinUCBPolicy

        env = RecSysEnv(EnvConfig(mode="ecommerce", seed=42))
        pol = LinUCBPolicy(env.n_items, env.cfg.latent_dim, alpha=0.8, seed=42)
        recommender = TwoStageRecommender(env, pol)

    app = FastAPI(title="RL-RecSys Two-Stage Reranker API", version="0.1.0")
    app.state.recommender = recommender

    def _to_obs(
        user_vector: list[float],
        category_fatigue: list[float] | None,
        seen_items: list[int],
    ) -> RecObs:
        rec: TwoStageRecommender = app.state.recommender
        env = rec.env
        if len(user_vector) != env.cfg.latent_dim:
            raise HTTPException(
                status_code=422,
                detail=f"Expected user_vector of length {env.cfg.latent_dim}, got {len(user_vector)}.",
            )
        u = np.asarray(user_vector, dtype=np.float32)
        u /= np.linalg.norm(u) + 1e-8

        if category_fatigue is None:
            fat = np.zeros(env.n_categories, dtype=np.float32)
        elif len(category_fatigue) == env.n_categories:
            fat = np.asarray(category_fatigue, dtype=np.float32)
        else:
            raise HTTPException(
                status_code=422,
                detail=f"Expected category_fatigue of length {env.n_categories}.",
            )

        avail = np.ones(env.n_items, dtype=bool)
        for item_id in seen_items:
            if 0 <= item_id < env.n_items:
                avail[item_id] = False
        if not avail.any():
            raise HTTPException(status_code=400, detail="No available items left to recommend.")

        stats = np.array([len(seen_items) / env.cfg.max_steps, 1.0, 0.0, 0.0], dtype=np.float32)
        return RecObs(
            user_obs=u,
            category_fatigue=fat,
            session_stats=stats,
            available_mask=avail,
            recent_items=tuple(i for i in seen_items if 0 <= i < env.n_items),
            step=len(seen_items),
        )

    @app.get("/health")
    def health() -> dict:
        rec: TwoStageRecommender = app.state.recommender
        return {
            "status": "ok",
            "mode": rec.env.cfg.mode,
            "policy": rec.policy.name,
            "catalog_size": rec.env.n_items,
            "retrieval_k": rec.retrieval_k,
        }

    @app.post("/recommend")
    def recommend(req: RecommendRequest) -> dict:
        rec: TwoStageRecommender = app.state.recommender
        obs = _to_obs(req.user_vector, req.category_fatigue, req.seen_items)
        result = rec.recommend(obs, top_m=req.top_m)
        return {
            "policy": result.policy_name,
            "mode": result.mode,
            "latency_ms": result.latency_ms,
            "candidates_retrieved": len(result.candidates_retrieved),
            "slate": [item.__dict__ for item in result.ranked_slate],
        }

    @app.post("/feedback")
    def feedback(req: FeedbackRequest) -> dict:
        from rl_recsys.env import StepInfo

        rec: TwoStageRecommender = app.state.recommender
        if not (0 <= req.item_id < rec.env.n_items):
            raise HTTPException(status_code=422, detail="item_id out of range.")
        obs = _to_obs(req.user_vector, req.category_fatigue, req.seen_items)
        info = StepInfo(
            clicked=req.clicked,
            converted=req.converted,
            is_trap_item=bool(rec.env.catalog.is_trap[req.item_id]),
            is_cold_start_item=bool(rec.env.catalog.is_cold_start[req.item_id]),
            category=int(rec.env.catalog.categories[req.item_id]),
            patience_remaining=1.0,
            churned=False,
            true_click_prob=0.5,
        )
        rec.policy.update(obs, req.item_id, req.reward, obs, False, info, rec.env)
        return {"updated": True, "policy": rec.policy.name, "item_id": req.item_id}

    return app
