# RL-RecSys — Top-to-Bottom Reinforcement Learning for Recommendation Engines

A teaching-first, general-purpose Reinforcement Learning framework for Recommendation Systems — built from scratch in readable PyTorch & NumPy and verified across **both** major commercial domains:
- **Content / Feed (`mode="feed"`):** Watch time, topic boredom/fatigue, discovery novelty, clickbait traps, and session churn (YouTube / TikTok / Spotify / News).
- **E-commerce / Marketplace (`mode="ecommerce"`):** Conversion, profit margin, category saturation, low-margin click traps, and cold-start SKU launches (Amazon / Shopify / Delivery).

Every stage follows a **top-to-bottom** learning flow: **Why it exists → How it works intuitively → The exact equations (with every symbol explained in plain English) → Code & benchmark**.

---

## Measured Results on Your Laptop (200 Held-Out Sessions)

### Content / Feed Mode (`mode="feed"`)
| Algorithm | Paradigm | Session Return | Session Len | CTR | Trap % | Diversity | Serving Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `random` | Lower Bound | 6.91 | 9.8 / 20 | 0.59 | 21.0% | 4.88 / 6 | — |
| `popularity` | Heuristic | 0.51 | 3.4 / 20 | **0.88** | **97.8%** | 3.35 / 6 | — |
| `supervised_ctr` | Click-only Supervised | 8.34 | 9.8 / 20 | 0.77 | 36.3% | 5.18 / 6 | — |
| `linucb` | Linear Contextual Bandit | **19.69** | 18.7 / 20 | 0.64 | **0.1%** | 5.97 / 6 | **0.33 ms** |
| `neural_ts` | Neural Bayesian Bandit | **19.72** | 18.7 / 20 | 0.64 | 0.3% | 5.97 / 6 | — |
| `ppo_session` | Online Session RL (GRU+PPO) | **19.57** | **18.8 / 20** | 0.65 | 0.3% | **6.00 / 6** | **1.16 ms** |
| `offline_cql` | **Offline RL** *(static logs only!)* | **18.97** | 18.6 / 20 | 0.63 | **0.0%** | 5.97 / 6 | **0.56 ms** |

### E-commerce / Marketplace Mode (`mode="ecommerce"`)
| Algorithm | Paradigm | Session Profit | Session Len | CTR | Conv | Trap % | Serving Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `random` | Lower Bound | 6.32 | 11.1 / 20 | 0.59 | 0.38 | 20.4% | — |
| `popularity` | Heuristic | 8.61 | 13.9 / 20 | 0.69 | 0.46 | 29.7% | — |
| `supervised_ctr` | Click-only Supervised | 5.54 | 10.8 / 20 | **0.79** | **0.52** | **43.6%** | — |
| `linucb` | Linear Contextual Bandit | **14.91** | 18.0 / 20 | 0.66 | 0.47 | **0.2%** | **0.22 ms** |
| `neural_ts` | Neural Bayesian Bandit | **14.77** | 17.9 / 20 | 0.66 | 0.46 | 1.8% | — |
| `ppo_session` | Online Session RL (GRU+PPO) | **14.78** | 17.9 / 20 | 0.66 | 0.46 | 0.3% | **1.00 ms** |
| `offline_cql` | **Offline RL** *(static logs only!)* | **13.24** | **18.1 / 20** | 0.67 | 0.48 | 2.6% | **0.47 ms** |

> **The #1 RecSys Insight in One Glance:** Look at `supervised_ctr` and `popularity` — they have the **highest click rates (0.79–0.88 CTR)** and even the highest conversion rate in e-commerce, yet produce **2.4×–38× LESS business value** than RL because optimizing clicks feeds users clickbait & low-margin traps and drives them to churn!

---

## Top-to-Bottom Curriculum (Read & Run in Order)

### Stage 1 — The Environment & Why Classic RecSys Fails
**Files:** [`src/rl_recsys/env.py`](src/rl_recsys/env.py), [`src/rl_recsys/baselines.py`](src/rl_recsys/baselines.py), [`scripts/01_benchmark_baselines.py`](scripts/01_benchmark_baselines.py)

- **Why:** A recommender is not a static classifier—every recommendation changes the user's future state (category fatigue, remaining patience, and whether they stay or churn).
- **Core equations:**
  $$\text{affinity}(u, i) = (u \cdot v_i) + q_i - \beta_f f_t[c_i] + \text{novel}(c_i)$$
  $$P(\text{click} \mid s_t, i) = \sigma\!\left(2.2\,\text{affinity}(u, i) + \text{clickbait}_i - 0.35\right)$$
  - $u \cdot v_i$: dot product measuring how closely item $i$ matches user $u$'s latent taste.
  - $f_t[c_i]$: category fatigue/saturation (grows every time you repeat category $c_i$, decays slowly when you diversify).
  - $\text{clickbait}_i$: artificially boosts clicks while hurting watch-time / margin and draining user patience toward churn (`done = True`).

```bash
uv run python scripts/01_benchmark_baselines.py
```

---

### Stage 2 — Contextual Bandits (`LinUCB` & `Neural Thompson Sampling`)
**Files:** [`src/rl_recsys/bandits.py`](src/rl_recsys/bandits.py), [`scripts/02_train_bandits.py`](scripts/02_train_bandits.py)

- **Why:** Bandits optimize **true business reward** $r_t$ instead of raw clicks, AND solve **exploration vs. exploitation** mathematically so newly launched cold-start items get discovered quickly.
- **How `LinUCB` works ("Optimism Under Uncertainty"):**
  $$\hat{\theta}_a = A_a^{-1} b_a, \qquad \text{UCB}(a) = \underbrace{\hat{\theta}_a^\top x}_{\text{expected reward}} + \underbrace{\alpha \sqrt{x^\top A_a^{-1} x}}_{\text{uncertainty bonus}}$$
  - $A_a = \lambda I + \sum x x^\top$ tracks how much data we've seen for item $a$ in each feature direction (updated online in $O(d^2)$ via the **Sherman–Morrison** rank-1 formula).
  - When a brand-new cold-start item arrives, $A_a = \lambda I$ is small, so $A_a^{-1}$ is large → the uncertainty bonus spikes → `LinUCB` immediately tests it!
- **How `Neural Thompson Sampling` works:** Learns nonlinear features $\phi(x)$ with a PyTorch MLP, keeps a Gaussian posterior $w \sim \mathcal{N}(\mu, v^2 \Sigma)$ on the last layer, and **samples one plausible weight vector** $\tilde{w}$ per decision.

```bash
uv run python scripts/02_train_bandits.py
```

---

### Stage 3 — Long-Term Session RL (`Session-GRU + PPO`)
**Files:** [`src/rl_recsys/ppo.py`](src/rl_recsys/ppo.py), [`scripts/03_train_ppo.py`](scripts/03_train_ppo.py)

- **Why:** Bandits assume $\gamma = 0$ (only care about right now). Full RL maximizes **discounted cumulative session return** $G_t = \sum_{k \ge 0} \gamma^k r_{t+k}$, learning how to pace a 20-step session so users never burn out.
- **Core equations:**
  - **Generalized Advantage Estimation (GAE):**
    $$\delta_t = r_t + \gamma(1 - d_t)V(s_{t+1}) - V(s_t), \qquad \hat{A}_t = \delta_t + (\gamma\lambda)(1 - d_t)\hat{A}_{t+1}$$
    *Plain English:* $\delta_t$ is the "surprise" (actual reward + future value minus what the Critic expected). $\hat{A}_t > 0$ means this item beat expectations!
  - **PPO Clipped Surrogate Objective:**
    $$\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}, \qquad L^{\text{CLIP}} = -\mathbb{E}\!\left[\min\!\big(\rho_t \hat{A}_t,\; \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\hat{A}_t\big)\right]$$
    *Plain English:* The `clip` rail ($\epsilon = 0.2$) stops any single noisy batch from swinging policy probabilities too aggressively.

```bash
uv run python scripts/03_train_ppo.py
```

---

### Stage 4 — Offline RL (`CQL`) & Off-Policy Evaluation (`IPS` / `Doubly Robust`)
**Files:** [`src/rl_recsys/offline.py`](src/rl_recsys/offline.py), [`scripts/04_offline_rl_and_ope.py`](scripts/04_offline_rl_and_ope.py)

- **Why:** Real companies can't let untrained agents experiment wildly on live customers. You train **offline** on historical logs collected by your old recommender ($\pi_0$) and **evaluate off-policy** before deploying!
- **Off-Policy Evaluation (Doubly Robust — Industry Gold Standard):**
  $$w_i = \min\!\left(\frac{\pi_e(a_i \mid s_i)}{\pi_0(a_i \mid s_i)},\, M\right), \qquad \hat{V}_{\text{DR}}(\pi_e) = \frac{1}{N}\sum_{i=1}^N \left[\sum_a \pi_e(a \mid s_i)\hat{r}(s_i, a) + w_i\big(r_i - \hat{r}(s_i, a_i)\big)\right]$$
  *Plain English:* Starts with a reward-model guess $\hat{r}$ (low variance) and uses importance-weighted residuals $w_i(r_i - \hat{r})$ to remove bias. Accurate if **either** $\hat{r}$ **or** $\pi_0$ is accurate!
- **Conservative Q-Learning (CQL):**
  $$L_{\text{CQL}} = \alpha_{\text{cql}}\,\mathbb{E}\!\left[\log\sum_{a' \in \mathcal{A}(s)} e^{Q(s, a')} - Q(s, a_{\text{logged}})\right] + \frac{1}{2}\mathbb{E}\!\left[(Q(s, a) - y_t)^2\right]$$
  *Plain English:* Pushes DOWN Q-values of unseen/out-of-distribution actions (`logsumexp`) while preserving Q-values of actions actually observed in the logs—eliminating offline Q-hallucination!

```bash
uv run python scripts/04_offline_rl_and_ope.py
```

---

### Stage 5 — Production Two-Stage Retrieval + RL Reranker & FastAPI Service
**Files:** [`src/rl_recsys/reranker.py`](src/rl_recsys/reranker.py), [`scripts/05_compare_all.py`](scripts/05_compare_all.py)

- **Why:** Production catalogs have millions of items. Stage A uses fast vector similarity (`u · v_i` + reserved cold-start exploration slots) to narrow $N \to K$ candidates; Stage B runs any pluggable RL policy (`LinUCB`, `PPO`, `CQL`) on only those $K$ candidates in **~0.2–1.2 ms**!
- **Train all models, save datasets/checkpoints/logs, and generate all 4 PNG charts (`runs/`):**
  ```bash
  uv run python scripts/06_train_and_plot.py
  ```
  Outputs saved under `runs/`:
  - `runs/data/logged_sessions_{feed,ecommerce}.jsonl` — inspectable historical click/reward logs
  - `runs/checkpoints/{feed,ecommerce}/` — trained `linucb.npz`, `neural_ts.pt`, `ppo_session.pt`, `offline_cql.pt`
  - `runs/training_logs/` — per-episode, per-PPO-update, and per-CQL-epoch metrics
  - `runs/charts/` — `feed_learning_curves.png`, `ecommerce_learning_curves.png`, `benchmark_comparison.png`, `ope_validation.png`
- **Run the unified 7-algorithm benchmark:**
  ```bash
  uv run python scripts/05_compare_all.py
  ```
- **Run the FastAPI microservice locally:**
  ```bash
  uv run uvicorn rl_recsys.reranker:create_app --factory --reload --port 8000
  ```
- **Run all unit tests & linter:**
  ```bash
  uv run pytest -v
  uv run ruff check src scripts tests
  ```

---

### Stage 7 — From Messy Production SQLite Tables to Profitable Offline RL & OPE
**Files:** [`src/rl_recsys/messy_etl.py`](src/rl_recsys/messy_etl.py), [`scripts/07_messy_db_to_rl.py`](scripts/07_messy_db_to_rl.py), [`tests/test_messy_etl.py`](tests/test_messy_etl.py)

- **Why:** Real production databases don't store `reward`, `category_fatigue`, or `logging_propensity` — they store messy raw tables (`raw_impressions`, `raw_clicks`, `raw_orders`, `raw_returns`) logged by a biased legacy Popularity + Random system with duplicate retries, slot position bias, delayed orders, and delayed product returns.
- **How our Stage 7 pipeline cleans and converts it:**
  1. **Deduplicate & 30-min Sessionize:** Drops retry duplicates and cuts sessions on 30-minute inactivity gaps (`done = True`).
  2. **Delayed Attribution & Position-Debiased Business Reward:** Joins clicks (`+120s`), delayed orders (`+24h`), and returns (`order_id`), applies normalized inverse slot-examination weights $\hat{w}_{\text{pos}} \propto \text{CTR}(0)/\text{CTR}(\text{pos})$, and penalizes bounces and returns.
  3. **Strictly Causal Point-in-Time Fatigue:** Reconstructs $f_t[c] = \sum_{k < t, c_k = c} \Delta_f e^{-(t - t_k)/\tau}$ using ONLY events strictly prior to timestamp $t$.
  4. **Propensity Recovery:** Trains a behavior-policy neural classifier $\hat{\pi}_0(a \mid s)$ to recover missing logging propensities for **Doubly Robust OPE** and **IPW-debiased Offline CQL**.

```bash
uv run python scripts/07_messy_db_to_rl.py
```
Outputs `runs/data/messy_prod.db` (inspectable SQLite DB) and `runs/charts/messy_db_pipeline.png`:

| Policy | Trained On | Live Profit | Session Len | Trap % | DR OPE *(recovered $\hat{\pi}_0$)* | True Step Profit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `random` | — | `$6.34` | 11.1 | 20.4% | `0.312` | `0.578` |
| `popularity` | Legacy online | `$8.83` | 14.5 | 22.3% | `0.287` | `0.613` |
| `cql_naive_clicks` | Messy DB *(clicks only)* | `$7.49` | 13.0 | 29.3% | `0.392` | `0.571` |
| **`cql_business`** | **Messy DB *(delayed orders − returns)*** | **`$12.14`** | **16.4** | **3.9%** | **`0.632`** | **`0.744`** |
