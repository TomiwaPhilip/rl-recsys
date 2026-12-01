"""Stage 7: From Messy Production SQLite Tables to Clean Offline RL & OPE.

=============================================================================
TOP-TO-BOTTOM TEACHING GUIDE
=============================================================================

1. WHY DOES THIS STAGE EXIST?
   In real companies, your database does NOT have a clean `rl_transitions` table
   with `reward`, `category_fatigue`, and `logging_propensity` columns!
   Instead, you inherit messy relational tables written by a legacy Popularity +
   Random recommender:
     - `raw_users`       : rough user profile vectors
     - `raw_impressions` : what was shown, at what `slot_position`, with ~4%
                           duplicate frontend retry rows and NO session_id!
     - `raw_clicks`      : logged ONLY when a user clicked (with dwell time)
     - `raw_orders`      : DELAYED purchases arriving minutes to 18 hours later!
     - `raw_returns`     : DELAYED product returns arriving days later (cheap
                           loss-leader trap items get returned heavily!)

2. HOW WE TURN DIRTY DB TABLES INTO RL-READY TRANSITIONS (5 PRODUCTION STEPS)

   Step 1 — Deduplicate & Sessionize:
     Remove duplicate `(user_id, item_id)` retries within 5 seconds, sort each
     user's timeline chronologically, and cut a new session whenever the gap
     between consecutive impressions exceeds 30 minutes (`1800 s` -> `done=True`).

   Step 2 — Delayed Attribution Join & Business Reward Engineering:
     Join clicks within `[t, t + 120s]`, orders within `[click_t, click_t + 24h]`,
     and returns by `order_id`. Then compute scalar business reward `r_t`:

       r_t = 0.05 * click_t
           + 0.20 * min(dwell_t / 30, 1)
           + (price_t - cost_t) * 1[ordered AND NOT returned]
           - 0.80 * 1[returned]

     Notice the power: because we kept raw event tables, we can compare training
     Offline CQL on **naive click reward** (`r_naive = click_t`) vs. **business
     reward** (`r_t`) on the EXACT same database!

   Step 3 — Strictly Causal (Point-in-Time) State Reconstruction:
     Reconstruct `category_fatigue` strictly from impressions BEFORE timestamp `t`
     using exponential time-decay (ZERO future leakage!):

       f_t[c] = min(1.5, sum_{k < t, cat(k) == c} inc * exp(-(t - t_k) / tau))

     - `t - t_k`: seconds elapsed since earlier impression `k` in category `c`
     - `tau`    : decay half-life constant (e.g., 180 seconds)

   Step 4 — Position Bias Diagnostics:
     Top slots (`slot_position = 0`) get far more clicks than bottom slots
     (`slot_position = 4`) regardless of item quality. We measure empirical
     per-slot CTR `CTR(pos)` and compute inverse position weights
     `1 / (CTR(pos) / CTR(0))` to diagnose slot skew.

   Step 5 — Recover Missing Logging Propensities `pi_hat_0(a | s)`:
     Because the legacy Popularity+Random system never logged `propensity`, we
     fit a small behavior-policy neural classifier on `(state -> item_shown)`
     to estimate `pi_hat_0(a | s)` for Doubly Robust Off-Policy Evaluation!
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rl_recsys.baselines import PopularityPolicy, evaluate_policy
from rl_recsys.env import RecObs, RecSysEnv
from rl_recsys.offline import LoggedTransition

POSITION_EXAMINATION_PROBS: tuple[float, ...] = (1.00, 0.84, 0.70, 0.58, 0.48)


@dataclass
class MessyDBStats:
    """Summary of raw messy production tables before ETL cleaning."""

    db_path: str
    raw_users: int
    raw_impressions: int
    duplicate_impressions_injected: int
    raw_clicks: int
    raw_orders: int
    raw_returns: int
    top_20pct_item_impression_share: float


@dataclass
class ETLReport:
    """Diagnostics produced by the Point-in-Time Messy DB -> RL ETL pipeline."""

    raw_impressions: int
    deduped_impressions: int
    duplicates_removed: int
    sessions_reconstructed: int
    clicks_attributed: int
    delayed_orders_attributed: int
    returns_penalized: int
    slot_ctr: dict[int, float]
    trap_return_rate: float
    quality_return_rate: float
    mean_propensity_accuracy_top5: float


def generate_messy_production_db(
    env: RecSysEnv,
    db_path: Path,
    n_users: int = 120,
    sessions_per_user: int = 3,
    popularity_ratio: float = 0.80,
    duplicate_rate: float = 0.04,
    seed: int = 42,
) -> MessyDBStats:
    """Simulate a realistic messy SQLite production DB logged by a Popularity + Random legacy system.

    Includes:
      - 80% Popularity / 20% Random selection bias (skewing impressions onto top/trap items)
      - Duplicate frontend retry impressions (~4%)
      - Slot position bias (slots 0..4 have decreasing examination probability)
      - Delayed order timestamps (5 min to 18 hours after click)
      - Delayed returns (trap items suffer a 45% return rate vs 5% for quality items!)
      - ZERO `reward`, ZERO `session_id`, ZERO `category_fatigue`, ZERO `propensity` columns!
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    rng = np.random.default_rng(seed)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE raw_users (
            user_id INTEGER PRIMARY KEY,
            profile_json TEXT NOT NULL
        );
        CREATE TABLE raw_impressions (
            impression_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            item_id INTEGER NOT NULL,
            slot_position INTEGER NOT NULL,
            ts REAL NOT NULL
        );
        CREATE TABLE raw_clicks (
            click_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            item_id INTEGER NOT NULL,
            dwell_seconds REAL NOT NULL,
            ts REAL NOT NULL
        );
        CREATE TABLE raw_orders (
            order_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            item_id INTEGER NOT NULL,
            price REAL NOT NULL,
            cost REAL NOT NULL,
            ts REAL NOT NULL
        );
        CREATE TABLE raw_returns (
            return_id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL,
            item_id INTEGER NOT NULL,
            ts REAL NOT NULL
        );
        """
    )

    # Warm up a legacy Popularity policy so the DB has realistic heavy popularity skew
    legacy_pop = PopularityPolicy(env.n_items, seed=seed)
    evaluate_policy(env, legacy_pop, n_episodes=80, seed_offset=50, online_update=True, greedy=False)

    base_ts = 1_730_000_000.0
    dup_count = 0
    item_imp_counts = np.zeros(env.n_items, dtype=np.int64)
    total_imps = 0
    total_clicks = 0
    total_orders = 0
    total_returns = 0

    for uid in range(n_users):
        # Sample persistent user profile across multiple sessions (spaced days apart)
        first_obs = env.reset(seed=30_000 + uid)
        user_true_vec = env._user_true.copy()
        user_obs_vec = first_obs.user_obs.copy()
        cur.execute(
            "INSERT INTO raw_users (user_id, profile_json) VALUES (?, ?)",
            (uid, json.dumps([round(float(v), 4) for v in user_obs_vec])),
        )

        user_ts = base_ts + uid * 900.0
        for s_idx in range(sessions_per_user):
            # Restore this user's true taste for a new session 1-3 days later
            obs = env.reset(seed=40_000 + uid * 10 + s_idx)
            env._user_true = user_true_vec.copy()
            env._user_obs = user_obs_vec.copy()
            obs = env._make_obs()

            done = False
            while not done:
                valid = np.flatnonzero(obs.available_mask)
                if rng.random() < popularity_ratio:
                    action = legacy_pop.select_action(obs, env, greedy=False)
                else:
                    action = int(rng.choice(valid))

                slot_pos = int(rng.integers(0, len(POSITION_EXAMINATION_PROBS)))
                exam_prob = POSITION_EXAMINATION_PROBS[slot_pos]

                # Step environment to get true underlying user interest
                next_obs, _sim_reward, done, info = env.step(action)
                legacy_pop.update(obs, action, _sim_reward, next_obs, done, info, env)

                # Apply real-world position examination bias: user may not even see lower slots!
                observed_click = bool(info.clicked and (rng.random() < exam_prob))

                cur.execute(
                    "INSERT INTO raw_impressions (user_id, item_id, slot_position, ts) VALUES (?, ?, ?, ?)",
                    (uid, action, slot_pos, user_ts),
                )
                total_imps += 1
                item_imp_counts[action] += 1

                # Inject realistic duplicate frontend retry impressions (~4%)
                if rng.random() < duplicate_rate:
                    cur.execute(
                        "INSERT INTO raw_impressions (user_id, item_id, slot_position, ts) VALUES (?, ?, ?, ?)",
                        (uid, action, slot_pos, user_ts + float(rng.uniform(0.2, 2.5))),
                    )
                    total_imps += 1
                    dup_count += 1

                if observed_click:
                    dwell = float(rng.uniform(3.0, 9.0) if info.is_trap_item else rng.uniform(15.0, 45.0))
                    click_ts = user_ts + float(rng.uniform(1.0, 18.0))
                    cur.execute(
                        "INSERT INTO raw_clicks (user_id, item_id, dwell_seconds, ts) VALUES (?, ?, ?, ?)",
                        (uid, action, dwell, click_ts),
                    )
                    total_clicks += 1

                    if info.converted or (env.cfg.mode == "feed" and not info.is_trap_item and rng.random() < 0.35):
                        margin = float(env.catalog.margin[action])
                        cost = float(rng.uniform(1.0, 4.0))
                        price = cost + margin
                        # Delayed order: arrives 5 minutes to 18 hours AFTER the click!
                        order_ts = click_ts + float(rng.uniform(300.0, 18.0 * 3600.0))
                        cur.execute(
                            "INSERT INTO raw_orders (user_id, item_id, price, cost, ts) VALUES (?, ?, ?, ?, ?)",
                            (uid, action, round(price, 3), round(cost, 3), order_ts),
                        )
                        order_id = int(cur.lastrowid)
                        total_orders += 1

                        # Trap items have a high delayed return rate (45%) vs quality items (5%)
                        ret_prob = 0.45 if info.is_trap_item else 0.05
                        if rng.random() < ret_prob:
                            return_ts = order_ts + float(rng.uniform(24.0 * 3600.0, 72.0 * 3600.0))
                            cur.execute(
                                "INSERT INTO raw_returns (order_id, user_id, item_id, ts) VALUES (?, ?, ?, ?)",
                                (order_id, uid, action, return_ts),
                            )
                            total_returns += 1

                # Advance clock by 20-75 seconds within the same session
                user_ts += float(rng.uniform(20.0, 75.0))
                obs = next_obs

            # Jump clock forward by 1-3 days before next session
            user_ts += float(rng.uniform(24.0 * 3600.0, 72.0 * 3600.0))

    conn.commit()
    conn.close()

    top_k = max(1, env.n_items // 5)
    sorted_counts = np.sort(item_imp_counts)[::-1]
    top20_share = float(sorted_counts[:top_k].sum() / max(1, int(item_imp_counts.sum())))

    return MessyDBStats(
        db_path=str(db_path),
        raw_users=n_users,
        raw_impressions=total_imps,
        duplicate_impressions_injected=dup_count,
        raw_clicks=total_clicks,
        raw_orders=total_orders,
        raw_returns=total_returns,
        top_20pct_item_impression_share=round(top20_share, 3),
    )


class _BehaviorPolicyNet(nn.Module):
    """Behavior-policy classifier `pi_hat_0(a | s)` recovering missing logging propensities."""

    def __init__(self, state_dim: int, n_items: int, hidden_dim: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_items),
        )

    def forward(self, state: torch.Tensor, available_mask: torch.Tensor) -> torch.Tensor:
        logits = self.net(state)
        return logits.masked_fill(~available_mask, -1e9)


def estimate_missing_propensities(
    states: np.ndarray,
    masks: np.ndarray,
    actions: np.ndarray,
    n_items: int,
    epochs: int = 12,
    lr: float = 4e-3,
    min_propensity: float = 0.015,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Fit a behavior policy `pi_hat_0(a | s)` on historical impressions to recover propensities."""
    torch.manual_seed(seed)
    model = _BehaviorPolicyNet(states.shape[1], n_items)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    S = torch.from_numpy(states)
    M = torch.from_numpy(masks)
    A = torch.from_numpy(actions)

    n = len(actions)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, 128):
            idx = perm[start : start + 128]
            opt.zero_grad(set_to_none=True)
            logits = model(S[idx], M[idx])
            loss = F.cross_entropy(logits, A[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(S, M)
        probs = F.softmax(logits, dim=-1).numpy()
        # Top-5 accuracy measures how well we reconstructed the legacy logger's behavior
        top5 = np.argsort(-probs, axis=-1)[:, :5]
        top5_acc = float(np.mean([actions[i] in top5[i] for i in range(n)]))
        chosen_p = probs[np.arange(n), actions]
        # Floor tiny propensities to stabilize IPS/DR variance
        chosen_p = np.clip(chosen_p, min_propensity, 1.0)
    return chosen_p.astype(np.float64), round(top5_acc, 3)


def run_messy_db_etl(
    db_path: Path,
    env: RecSysEnv,
    reward_mode: str = "business",
    session_gap_sec: float = 1800.0,
    dedup_window_sec: float = 5.0,
    fatigue_tau_sec: float = 180.0,
    order_window_sec: float = 24.0 * 3600.0,
    seed: int = 42,
) -> tuple[list[LoggedTransition], ETLReport]:
    """Clean a messy SQLite production DB into strictly causal, RL-ready `LoggedTransition`s.

    Args:
        reward_mode:
            - `"business"`: engineered reward (click + dwell + delayed order margin - return penalty)
            - `"naive_clicks"`: raw binary clicks only (to show why reward engineering matters!)
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    users: dict[int, np.ndarray] = {
        int(uid): np.asarray(json.loads(pjson), dtype=np.float32)
        for uid, pjson in cur.execute("SELECT user_id, profile_json FROM raw_users")
    }
    raw_imps = list(
        cur.execute(
            "SELECT impression_id, user_id, item_id, slot_position, ts "
            "FROM raw_impressions ORDER BY user_id, ts, impression_id"
        )
    )
    clicks_by_key: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for uid, item_id, dwell, ts in cur.execute(
        "SELECT user_id, item_id, dwell_seconds, ts FROM raw_clicks ORDER BY ts"
    ):
        clicks_by_key[(int(uid), int(item_id))].append((float(ts), float(dwell)))

    orders_by_key: dict[tuple[int, int], list[tuple[int, float, float]]] = defaultdict(list)
    for oid, uid, item_id, price, cost, ts in cur.execute(
        "SELECT order_id, user_id, item_id, price, cost, ts FROM raw_orders ORDER BY ts"
    ):
        orders_by_key[(int(uid), int(item_id))].append((int(oid), float(ts), float(price - cost)))

    returned_orders: set[int] = {
        int(oid) for (oid,) in cur.execute("SELECT order_id FROM raw_returns")
    }
    conn.close()

    # Step 1: Deduplicate rapid frontend retry impressions & split into sessions (30-min gap)
    deduped_by_user: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    duplicates_removed = 0
    last_seen: dict[tuple[int, int], float] = {}

    for _imp_id, uid, item_id, slot_pos, ts in raw_imps:
        uid_i, item_i, pos_i, ts_f = int(uid), int(item_id), int(slot_pos), float(ts)
        prev_ts = last_seen.get((uid_i, item_i))
        if prev_ts is not None and (ts_f - prev_ts) <= dedup_window_sec:
            duplicates_removed += 1
            continue
        last_seen[(uid_i, item_i)] = ts_f
        deduped_by_user[uid_i].append((item_i, pos_i, ts_f))

    # Pre-pass: estimate empirical slot position bias CTR(pos) directly from raw DB tables
    # so we can apply Inverse Position Propensity Weighting (Joachims et al., 2017):
    #   exam_hat(pos) = CTR(pos) / CTR(0)
    #   pos_weight(pos) = clip(1 / exam_hat(pos), 1.0, 2.2)
    pre_slot_imps: dict[int, int] = defaultdict(int)
    pre_slot_clicks: dict[int, int] = defaultdict(int)
    for uid, events in deduped_by_user.items():
        for item_i, pos_i, ts_f in events:
            pre_slot_imps[pos_i] += 1
            for c_ts, _c_dwell in clicks_by_key.get((uid, item_i), ()):
                if ts_f <= c_ts <= ts_f + 120.0:
                    pre_slot_clicks[pos_i] += 1
                    break
    slot_ctr_est = {
        pos: pre_slot_clicks[pos] / max(1, pre_slot_imps[pos]) for pos in sorted(pre_slot_imps)
    }
    top_slot_ctr = max(1e-4, slot_ctr_est.get(0, max(slot_ctr_est.values(), default=1.0)))
    raw_pos_w = {
        pos: float(np.clip(top_slot_ctr / max(1e-4, ctr_p), 1.0, 2.0))
        for pos, ctr_p in slot_ctr_est.items()
    }
    mean_pos_w = float(np.mean(list(raw_pos_w.values()))) if raw_pos_w else 1.0
    pos_debias_weight = {pos: w / max(1e-6, mean_pos_w) for pos, w in raw_pos_w.items()}

    # Track diagnostics (position bias, delayed attribution, return rates)
    slot_impressions: dict[int, int] = defaultdict(int)
    slot_clicks: dict[int, int] = defaultdict(int)
    clicks_attributed = 0
    orders_attributed = 0
    returns_penalized = 0
    trap_orders, trap_returns = 0, 0
    qual_orders, qual_returns = 0, 0
    sessions_count = 0

    # First pass builds transitions with placeholder propensity=1.0, then we fit pi_hat_0
    transitions: list[LoggedTransition] = []
    state_vecs: list[np.ndarray] = []
    mask_vecs: list[np.ndarray] = []
    action_ids: list[int] = []

    for uid, events in deduped_by_user.items():
        u_vec = users[uid]
        # Split user's timeline into sessions whenever gap > session_gap_sec
        sessions: list[list[tuple[int, int, float]]] = []
        current: list[tuple[int, int, float]] = []
        for ev in events:
            if current and (ev[2] - current[-1][2]) > session_gap_sec:
                sessions.append(current)
                current = []
            current.append(ev)
        if current:
            sessions.append(current)

        for sess in sessions:
            sessions_count += 1
            fatigue = np.zeros(env.n_categories, dtype=np.float32)
            avail = np.ones(env.n_items, dtype=bool)
            recent: list[int] = []
            seen_cats: set[int] = set()
            last_r = 0.0
            total_r = 0.0
            prev_ts = sess[0][2]

            # Build strictly causal state at each impression step `t`
            step_records: list[tuple[RecObs, np.ndarray, np.ndarray, int, float]] = []
            for step_idx, (item_i, pos_i, ts_f) in enumerate(sess):
                # Exponential time-decay of fatigue strictly BEFORE timestamp `ts_f`
                dt = max(0.0, ts_f - prev_ts)
                if step_idx > 0:
                    fatigue = (fatigue * np.exp(-dt / fatigue_tau_sec)).astype(np.float32)

                # Ensure current logged item is marked available when constructing its state
                step_avail = avail.copy()
                step_avail[item_i] = True

                avg_r = total_r / max(1, step_idx)
                stats = np.array(
                    [
                        min(1.0, step_idx / max(1, env.cfg.max_steps)),
                        max(0.0, 1.0 - 0.05 * step_idx),
                        last_r,
                        avg_r,
                    ],
                    dtype=np.float32,
                )
                obs = RecObs(
                    user_obs=u_vec.copy(),
                    category_fatigue=fatigue.copy(),
                    session_stats=stats,
                    available_mask=step_avail,
                    recent_items=tuple(recent),
                    step=step_idx,
                )
                # Set internal env seen_categories cleanly for pair feature construction
                env._seen_categories = set(seen_cats)
                pf = env.build_pair_features(obs)
                s_flat = env.encode_state(obs)

                # Step 2: Delayed attribution join for clicks -> orders -> returns
                slot_impressions[pos_i] += 1
                clicked = False
                dwell = 0.0
                matched_click_ts = ts_f
                for c_ts, c_dwell in clicks_by_key.get((uid, item_i), ()):
                    if ts_f <= c_ts <= ts_f + 120.0:
                        clicked = True
                        dwell = c_dwell
                        matched_click_ts = c_ts
                        break

                ordered = False
                returned = False
                margin = 0.0
                if clicked:
                    slot_clicks[pos_i] += 1
                    clicks_attributed += 1
                    for oid, o_ts, o_margin in orders_by_key.get((uid, item_i), ()):
                        if matched_click_ts <= o_ts <= matched_click_ts + order_window_sec:
                            ordered = True
                            margin = o_margin
                            orders_attributed += 1
                            is_ret = oid in returned_orders
                            if env.catalog.is_trap[item_i]:
                                trap_orders += 1
                                trap_returns += int(is_ret)
                            else:
                                qual_orders += 1
                                qual_returns += int(is_ret)
                            if is_ret:
                                returned = True
                                returns_penalized += 1
                            break

                # Compute reward from raw product events
                if reward_mode == "naive_clicks":
                    reward = 1.0 if clicked else 0.0
                else:
                    # Position-debiased business reward:
                    # - Short-dwell bounce (< 10s, no order) gets a negative dissatisfaction signal
                    # - Kept delayed order earns position-debiased profit margin
                    # - Returned order incurs reverse-logistics & trust penalty (-1.20)
                    p_w = pos_debias_weight.get(pos_i, 1.0)
                    if not clicked:
                        reward = 0.0
                    elif ordered and returned:
                        reward = -1.20
                    elif ordered and not returned:
                        reward = float(p_w * margin + 0.15 * min(dwell / 30.0, 1.0))
                    elif dwell < 10.0:
                        reward = -0.15
                    else:
                        reward = float(0.15 * min(dwell / 30.0, 1.0))

                step_records.append((obs, pf, s_flat, item_i, float(reward)))

                # Advance causal state AFTER step `t`
                cat = int(env.catalog.categories[item_i])
                fatigue[cat] = min(1.5, float(fatigue[cat]) + env.cfg.fatigue_increment)
                seen_cats.add(cat)
                avail[item_i] = False
                recent.append(item_i)
                last_r = float(reward)
                total_r += float(reward)
                prev_ts = ts_f

            # Assemble `(s_t, a_t, r_t, s_{t+1}, done_t)` transitions for this session
            for i, (obs, pf, s_flat, act, rew) in enumerate(step_records):
                is_last = i == len(step_records) - 1
                if is_last:
                    next_pf = pf.copy()
                    next_mask = obs.available_mask.copy()
                else:
                    next_obs, next_pf, _, _, _ = step_records[i + 1]
                    next_mask = next_obs.available_mask.copy()

                transitions.append(
                    LoggedTransition(
                        obs=obs,
                        pair_feats=pf,
                        available_mask=obs.available_mask.copy(),
                        action=act,
                        reward=rew,
                        next_pair_feats=next_pf,
                        next_available_mask=next_mask,
                        done=is_last,
                        logging_propensity=1.0,  # filled right below by behavior classifier
                    )
                )
                state_vecs.append(s_flat)
                mask_vecs.append(obs.available_mask.copy())
                action_ids.append(act)

    # Step 5: Recover missing logging propensities via behavior-policy classifier
    est_props, top5_acc = estimate_missing_propensities(
        np.stack(state_vecs),
        np.stack(mask_vecs),
        np.array(action_ids, dtype=np.int64),
        n_items=env.n_items,
        seed=seed,
    )
    for tr, p_hat in zip(transitions, est_props, strict=True):
        tr.logging_propensity = float(p_hat)

    slot_ctr = {
        pos: round(slot_clicks[pos] / max(1, slot_impressions[pos]), 3)
        for pos in sorted(slot_impressions)
    }
    report = ETLReport(
        raw_impressions=len(raw_imps),
        deduped_impressions=len(transitions),
        duplicates_removed=duplicates_removed,
        sessions_reconstructed=sessions_count,
        clicks_attributed=clicks_attributed,
        delayed_orders_attributed=orders_attributed,
        returns_penalized=returns_penalized,
        slot_ctr=slot_ctr,
        trap_return_rate=round(trap_returns / max(1, trap_orders), 3),
        quality_return_rate=round(qual_returns / max(1, qual_orders), 3),
        mean_propensity_accuracy_top5=top5_acc,
    )
    return transitions, report


def inspect_messy_db_sample_rows(db_path: Path, limit: int = 3) -> dict[str, list[dict]]:
    """Return a few sample rows from each messy SQLite table for teaching inspection."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    out: dict[str, list[dict]] = {}
    for tbl in ("raw_impressions", "raw_clicks", "raw_orders", "raw_returns"):
        rows = [dict(r) for r in cur.execute(f"SELECT * FROM {tbl} LIMIT ?", (limit,))]
        out[tbl] = rows
    conn.close()
    return out
