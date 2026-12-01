"""Tests for Stage 5: Two-Stage Retrieval + RL Reranker and FastAPI microservice."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from rl_recsys.bandits import LinUCBPolicy
from rl_recsys.env import EnvConfig, RecSysEnv
from rl_recsys.reranker import TwoStageRecommender, create_app


def test_two_stage_retrieval_prioritizes_cold_start_and_respects_seen_mask() -> None:
    env = RecSysEnv(EnvConfig(mode="ecommerce", n_items=40, seed=42))
    env.catalog.inject_cold_start_items([5, 11], np.random.default_rng(7))
    pol = LinUCBPolicy(env.n_items, env.cfg.latent_dim, alpha=0.8, seed=1)
    rec = TwoStageRecommender(env, pol, retrieval_k=10, exploration_slots=2, seed=1)

    obs = env.reset(seed=10)
    obs, _, _, _ = env.step(0)
    res = rec.recommend(obs, top_m=5)

    assert len(res.candidates_retrieved) == 10
    assert 0 not in res.candidates_retrieved
    assert len(res.ranked_slate) == 5
    # Cold-start items must be surfaced into Stage-A retrieval exploration slots
    assert 5 in res.candidates_retrieved or 11 in res.candidates_retrieved
    assert res.latency_ms >= 0.0


def test_fastapi_recommend_and_online_feedback_endpoints() -> None:
    env = RecSysEnv(EnvConfig(mode="feed", n_items=30, seed=42))
    pol = LinUCBPolicy(env.n_items, env.cfg.latent_dim, alpha=0.8, seed=2)
    app = create_app(TwoStageRecommender(env, pol, retrieval_k=10))
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["policy"] == "linucb"

    u_vec = [0.5, -0.2, 0.3, 0.1, -0.4, 0.6, 0.2, -0.1]
    r_rec = client.post("/recommend", json={"user_vector": u_vec, "seen_items": [0, 1], "top_m": 4})
    assert r_rec.status_code == 200
    body = r_rec.json()
    assert len(body["slate"]) == 4
    returned_ids = [item["item_id"] for item in body["slate"]]
    assert 0 not in returned_ids and 1 not in returned_ids

    # Send online feedback for the top recommended item and verify LinUCB updates its weights
    top_item = returned_ids[0]
    before_b = pol.b[top_item].copy()
    r_fb = client.post(
        "/feedback",
        json={"user_vector": u_vec, "item_id": top_item, "reward": 1.8, "clicked": True},
    )
    assert r_fb.status_code == 200
    assert not np.allclose(pol.b[top_item], before_b)
