# H-TERRAN v2: Unified 5-Layer ONNX Cognitive Hierarchy & 4-Stage Training Architecture

> **Design Objective**: Human-Grandmaster-trajectory StarCraft II Terran intelligence operating strictly within `< 1 MB` total ONNX weights and `< 1 ms/step` single-thread CPU inference — combining exact game-physics invariants with non-stationary belief modeling, pro-replay behavioral priors, potential-based credit assignment, and AlphaStar PFSP self-play.

---

## 1. Closed-Loop 5-Layer Cognitive Hierarchy

Unlike decoupled heuristics or monolithic end-to-end pixels-to-actions networks (which require 16+ TPUs and $10^{11}$ frames), **H-TERRAN v2** decomposes real-time strategy into five temporal & spatial abstractions coupled by a shared Fog-of-War belief state and potential function $\Phi(s) = V_{\text{winrate}}(s)$:

```mermaid
flowchart TD
    FoW["Fog-of-War Game State (Units, Tech, Economy, 60s Momentum)"]
    Belief["Layer 0: Empirical Bayes Opponent Belief Manifold<br/>Rule Logits ⊕ Unsupervised K-Means++ (K=6 Archetypes)"]
    Critic["Layer 5: Calibrated Value & Winrate Critic (winrate.onnx, 33–35 KB)<br/>2-Layer MLP(94 → 64 → 32 → 1) + Dropout + Out-of-Fold Temperature T"]
    Strat["Layer 1: Event-Driven Grand Strategy (strategy.onnx, 43 KB)<br/>8 Heads: Opening, Army, Growth, Stance, Trick, Air, Workers, Energy"]
    Tools["Layer 2: Sequential Macro Tool-Caller (macro_tools.onnx, 94 KB)<br/>1–2s Autoregressive Picks over 42 Legal Tools + Active Vision"]
    Battle["Layer 3: Engagement Commander (battle.onnx, 5 KB)<br/>Dueling Q(x,a) = V(x) + A(x,a) + 1.5s Shock Wakeup"]
    Micro["Layer 4: Egocentric Unit Micro (policy.onnx, 387 KB)<br/>Every 4 Frames, 112-Dim Ego Vector → 14 Masked Actions"]
    Exec["Deterministic Geometric & Physical Tool Layer<br/>Speed-Mining + Mineral Balance, 8-Skill AOE Dodge, Medivac Combat Rescue, Wall/Turret Placement"]

    FoW --> Belief
    Belief --> Critic
    Belief --> Strat
    Critic -- "winrate_ema + delta_30s + TD(λ) Credit" --> Strat
    Strat -- "Orders & Stance" --> Tools
    Critic -- "winrate_ema + TD(λ) AWR Weights" --> Tools
    Strat -- "Army Composition & Attack Timing" --> Battle
    Battle -- "Posture (charge/set_up/fall_back/dive/spare_vikings)" --> Micro
    Tools --> Exec
    Micro --> Exec
```

### Strict Division of Labor: ONNX Decisions vs. Geometric/Physical Execution

| Layer | Module / Artifact | Cadence | Decision Owned by ONNX | Deterministic Invariant Owned by Code |
|---|---|---|---|---|
| **0. Belief** | `bot/macro/archetype.py` + `backfill.py` | Continuous | Soft 6-archetype posterior (`ECONOMIC`, `ONE_BASE_ALLIN`, `TWO_BASE_TIMING`, `TECH_HARASS`, `AIR_CONTROL`, `MECH_HEAVY`) fused with unsupervised `K=6` enemy manifold | Strictly Fog-of-War legal feature extraction + zero-mismatch historical backfill |
| **1. Strategy** | `models/strategy.onnx` | Event-driven / 30s | All 8 strategic heads (`decides=True`; rule option masked out) | Action legality masks & rule-advice baseline features |
| **2. Macro** | `models/macro_tools.onnx` | 1–2s (up to 8 picks) | Exact build/research/expand/scan/vision (`HOLD_TOWER`, `SCOUT_MAP`) sequence | `Toolbox` resource/tech legality, anti-pocket building placement, speed-mining + `_balance_minerals()` |
| **3. Battle** | `models/battle.onnx` | 5s + 1.5s shock wakeup | Army engagement posture across 6 tactical modes | Tank siege/unsiege geometry, reactive Viking prey targeting |
| **4. Micro** | `models/policy.onnx` | Every 4 frames (~0.18s) | Kiting, focus-fire (`ATTACK_BEST`), Stimpack, range control, range/splash-gated red-HP pullback | 8-skill cross-race AOE/skillshot dodge (Ravager Bile, Storm, Disruptor, Nuke, Liberator Zone, KD8, Lurker, Cloud) + Medivac combat rescue |
| **5. Critic** | `models/winrate.onnx` | Continuous + Training | Calibrated full-game win probability $P(\text{win}\mid s_t)$, smooth EMA readout, surrender gate, and TD($\lambda$) potential $\Phi(s_t)$ | Dual-condition hopeless-state safety guard (0 false surrenders) |

---

## 2. The 4-Stage High-Sample-Efficiency Training Method (`train/pipeline.py`)

Reinforcement learning from sparse binary game outcomes ($\pm 1$ after 15–30 minutes) suffers extreme variance when representation or behavioral priors are weak. **H-TERRAN v2** enforces a strict four-stage progression where **each offline stage is pushed to convergence on held-out metrics before RL begins**:

### Stage 1: Deterministic Feature Backfill & Unsupervised Opponent Manifold
* **Problem Solved**: Appending new domain features normally zero-pads older games and pro replays, creating severe train/test covariate shift.
* **Method**:
  1. `backfill_strategy_features()` deterministically reconstructs derived economy & scouting ratios (`saturation_ratio`, `bank_ratio`, `arch_*`) from raw columns across **all 1,315+ historical games and 2019–2024 pro tournament replays (`pros.npz`)**.
  2. `fit_aligned_enemy_kmeans()` fits standardized **K-Means++ ($K=6$)** on the 12-dimensional Fog-of-War enemy subspace across 43,000+ states, aligns clusters to semantic archetypes via maximum-overlap matching, and fuses empirical RBF cluster likelihoods with domain logits (Empirical Bayes belief state).
  3. `MacroToolNet._build_col_map()` provides named-column projection so evolving `FEATURES` never breaks deployed `.onnx` models.

### Stage 2: Calibrated 2-Layer Value & Win-Probability Critic (`winrate.onnx`)
* **Architecture**: `Linear(D → 64) → Tanh → Dropout(0.15) → Linear(64 → 32) → Tanh → Dropout(0.15) → Linear(32 → 1)` trained with 1:1 win/loss balanced weights and `CHOSEN`-feature masking (preventing self-fulfilling action leakage).
* **Calibration**: 6-fold **game-grouped out-of-fold L-BFGS Temperature Scaling** ($T > 0$) minimizing held-out NLL, verified simultaneously on:
  * Weighted Brier score & NLL (Log-Loss)
  * 10-bin Expected Calibration Error (ECE)
  * Opening neutrality (`t < 30s` mean $\approx 50.0\%$)
  * Zero false surrenders across all won/drawn games.

### Stage 3: Pro-Replay Behavioral Prior + Potential-Based TD($\lambda$) RL
* **Layer 1 (`strategy.onnx`) — Pro Distillation → TD($\lambda$) KL-PPO**:
  1. **Supervised Prior**: Distill 2019–2024 Pro Terran tournament replays (`pros.npz`, `pros_2024.npz`) + top bot replays (`bots.npz`) with inverse-square-root rarity weighting andwinner-upweighting ($w_{\text{loss}} = 0.25 w_{\text{win}}$), holding unobserved heads via KL consistency (`keep=2.0`).
  2. **Potential-Based Credit Assignment**: Score every strategic decision using our calibrated 2-layer `winrate.onnx` as potential $\Phi(s_t)$:
     $$A_t = \sum_{k=0}^{T-t-1} \lambda^k \bigl(\Phi(s_{t+k+1}) - \Phi(s_{t+k})\bigr), \qquad \Phi(s_T) = \mathbb{I}[\text{won}]$$
  3. **KL-Anchored PPO**: Optimize clipped surrogate objective with per-head variance normalization and **KL anchor $\beta_{\text{KL}} D_{\text{KL}}(\pi_{\text{prior}} \parallel \pi_\theta)$** so the policy deviates from the Pro/Verified prior *only* where empirical advantage is statistically consistent.
* **Layer 2 (`macro_tools.onnx`) — TD($\lambda$) Advantage-Weighted Regression (AWR)**:
  * A single game contains ~500 sequential 1–2s tool picks; standard off-policy importance ratios $\prod \pi/\mu$ explode or collapse.
  * `fit_awr()` weights each recorded legal decision by clipped exponential TD($\lambda$) advantage blended with game outcome:
    $$w_t = \operatorname{clip}\!\Bigl(\exp\bigl(\hat{A}^{\text{TD}}_t / \tau\bigr)\cdot(0.6 + 0.8\,\text{won}),\; 0.2,\; 3.0\Bigr)$$
    achieving monotonic policy improvement strictly inside the support of valid build orders with zero ratio variance.

### Stage 4: Conservative Counterfactual Dueling Battle & Context-Gated Micro
* **Layer 3 (`battle.onnx`)**: Decomposes 30-second net resource trade gain into $Q(x, a) = V(x) + A(x, a)$ with $A(x, \text{RULES}) \equiv 0$, capped Inverse-Propensity Weighting ($\le 5\times$), heavy advantage $L_2$ shrinkage (`adv_decay=0.5`), and a conservative non-rule margin (`-0.15`, $150$ resources) folded into a single 5 KB 2-layer ONNX MLP.
* **Layer 4 (`policy.onnx`)**: Context-Conditional Range- & Splash-Aware Damage Sharing (`overlay_low_hp(..., range_splash_aware=True)`). Pulls back wounded bio (`HP < 32%`, weapon on cooldown) **if and only if** `enemy_reach < own_reach` AND `enemy_splash == 0` AND global `splash_alert == 0` — capturing the `+16%` win-rate surge against shorter-range armies (Roaches/Zealots/Zerglings) without sacrificing a single shot of DPS against long-range splash (Colossi/Tanks) or even-range Marine lines.

---

## 3. 4-Tier Post-Built-In-AI Verification Ladder & PFSP League

Once built-in `CheatMoney` / `CheatInsane` win rates approach saturation (85–95%+), model promotion is gated by four escalating benchmarks with **zero-regression enforcement**:

1. **54-Game Built-In Cheat Benchmark** (`CheatMoney` + `CheatInsane` × 3 races × 3 maps × 3 seeds, WSL `--jobs 12`): Hard floor — no candidate ships if total score regresses.
2. **16-Opponent Cross-Race AlphaStar PFSP League (`evaluation/league.py`)**:
   * **Macro/Tactical Exploiters**: `rules`, `exploiter_mech_air` (Viking air-control + Tanks), `exploiter_2base_tanks`, `exploiter_proxy`, `exploiter_marines`.
   * **9 Cross-Race Cheese & Harass Partners**: `cheese_cannon`, `cheese_cannon_creep`, `cheese_proxy_gate`, `cheese_proxy_barracks`, `cheese_proxy_bunker`, `cheese_main_bunker`, `cheese_twelve_pool`, `cheese_worker_rush`, `cheese_probe_duel`.
   * Next-round training opponents are sampled proportional to $\max(0.05, (1 - p_i)^2)$ (PFSP), automatically focusing compute on whichever strategy currently exploits the main agent.
3. **External Ladder Bot Gauntlet & Windows Retail 5.0.16 Verification** (`scripts/retail_bench.py`).
4. **AI Arena Live Elo & Human Match Replay Feedback Loop**.
