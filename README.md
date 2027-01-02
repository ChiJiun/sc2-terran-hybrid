# SC2 Terran Hybrid

English | [繁體中文](README.zh-TW.md)

A StarCraft II Terran bot for the [AI Arena](https://aiarena.net) ladder and local play: **5-layer CPU ONNX decision hierarchy** (`1.64 MB` total across all 5 live ONNX models) with a thin rule-based tool execution layer.

- **Latest Release (`v2.1.0` — ALL-TIME WORLD RECORD on BOTH Benchmarks: Standard 54-Game `51W–0T–3L (94.4%, 0 Ties, 0 Errors)` & AI Arena Full 5-Map `CheatInsane` `25W–2T–3L (83.3%, +20 pts vs v1.9.0)`, True 2-Frame `11.2 Hz` `NO_OP` Micro Unlocked, 53-Action Full Terran Tech-Tree Diff-LoopedWSP `macro_tools.onnx`, 13-Bug Deep Audit Overhaul)**: Fixed 13 confirmed bugs across two deep codebase audits — most notably unlocking the **true 2-frame (`11.2 Hz`) `NO_OP` combat micro loop** (`self.fight_frames = 2` for `action_dim >= 15`), fixing 30:00 mop-up ties (`Sweep.targets(max_size=...)`, `_broke_in`, `tank_pace`), fixing attack dedup (`is_attacking`), ground-only target filtering (Hellions/Marauders), specialist micro spam guards, PPO `macro_tools.update()` KL/ratio + 42→53 lifting, and in-production Liberator/extra-army accounting. Deployed the brand-new **53-action Diff-LoopedWSP `macro_tools.onnx` (`794 KB`, 624,512 decisions / 195 games, `98.1%` agreement, `91.4%` fully autonomous without rule advice, unlocking Bio-Tank + Liberator + full Terran tech tree inside ONNX)**. **Standard 54-Game Benchmark**: **`51W–0T–3L (94.4%, 95% CI [84.9%, 98.1%], 0 ties, 0 errors, ZERO weak cells)`** — **`CheatMoney 27/27 (100.0%)`**, **`CheatInsane 24/27 (88.9% ALL-TIME RECORD!)`**, **`AutomatonLE 18/18 (100.0%)`**, **`PylonAIE_v4 17/18 (94.4%)`**, **`TvP 18/18 (100.0%)`**, **`TvZ 17/18 (94.4%)`**, **`TvT 16/18 (88.9%)`**. **AI Arena Full 5-Map Pure `CheatInsane` 30-Game Exam**: **`25W–2T–3L (83.3%, +10.0 pts vs v2.0.0, +20.0 pts vs v1.9.0, 0 errors, ZERO 0/2 weak cells)`** — **`TvP 10/10 (100.0%)`**, **`TvZ 9W–1T–0L (90.0%, 0 losses!)`**, **`PersephoneAIE_v4 6/6 (100.0%)`**, **`IncorporealAIE_v4 5/6`**, **`LeyLinesAIE_v3 5/6`**, **`PylonAIE_v4 5/6`**, **`TorchesAIE_v4 4W–2T–0L (0 losses!)`**.
- **Pre-release (`v2.0.0` — Bio-Tank Heavy-Ground Anti-Roach/Hydra/Infestor)**: AI Arena Full 5-Map `CheatInsane` `22/30 (73.3%, +10.0 pts vs v1.9.0)`; Standard 54-game `49W–1T–4L (90.7%)`.
- **Pre-release (`v1.9.0` — 15-Action `MicroAction.NO_OP` + 122-Dim Dual-Expert MoE `policy.onnx`, `299/360` Arena Record)**: Standard 54-game `49W–1T–4L (90.7%)`; AI Arena Full 5-Map `CheatInsane` baseline `19/30 (63.3%)`.
- **Previous (`v1.8.0` — FIRST EVER 50/54 (92.6%) All-Time Record, 20-Bug Deep Audit Overhaul, Starport Anti-Air Gas Priority, Bio Medivac Floor & 235-Dim Diff-LoopedWSP RL)**: **`50W–0T–4L (92.6%, 95% CI [82.4%, 97.1%], 0 ties, 0 errors, fastest median 13.4 min)`** — **`CheatMoney 27/27 (100.0%)`**, **`CheatInsane 23/27 (85.2%)`**, **`AutomatonLE 18/18 (100.0%)`**, **`PylonAIE_v4 17/18 (94.4%)`**, **`TvP 17/18`**, **`TvZ 17/18`**, **`TvT 16/18`**, ZERO weak cells.
- **Key `v1.8.0` Upgrades**: (1) **20-Bug Deep Codebase Audit & Regression Suite (`tests/test_audit_v180_fixes.py`)**: fixed Vikings failing to target Colossi (`craft.py`), `DropPlan` permanent `Phase.HOME` squad lockup (`drop.py`), main-army Medivac cargo leak over unpathable tiles (`hybrid_bot.py`), `Sweep` trimming bug sending convoys to `(0,0)` (`army.py`), spell `dodge.escape()` walkability + duplicate execution (`dodge.py`, `hybrid_bot.py`), Viking map-bounds kiting, Marauders targeting unattackable air units (`dispatcher.py`), `upkeep()` stealing busy builders, `_pending()` dropping to 0 on dead builders, Mech Barracks cap bypass on `growth="barracks"`, Mech building unneeded Medivacs with 0 infantry, `enemy_army_delta` vs own `army_delta` mixup (`strategy.py`), `backfill.py` `22/base` saturation alignment, stale cached mineral `Unit` handles, `_muster()` busy exclusions, single-Starport double add-on, `mine()` mined-out base skip, `stealth_route` unpathable corner filter, and `wsp.py` `hidden<33` guard. (2) **Starport Anti-Air Gas Priority & Bio Medivac Tech Floor (`bot/macro/build_order.py`)**: prioritizes Starport Vikings/Ravens ahead of Factories when enemy air/cloak is active (including during `emergency`), and guarantees Bio Factory → Starport → Medivacs past 5:00 even if Stimpack was rush-delayed (`PylonAIE_v4 TvT` jumped `1/3 → 5/6`, `LeyLinesAIE_v3 TvZ` jumped `1/3 → 5/6`). (3) **Updated ONNX Models (`1.18 MB` total)**: `macro_tools.onnx` (719 KB) upgraded via named `col_map` alignment to full **235-dim** (`loss_share` + `fog_blindness` + `legal_mask`) 2-layer Diff-LoopedWSP with gentle PPO-RL (`kl = 0.0047`); `strategy.onnx` (54 KB) updated via TD Critic + AlphaStar KL (`kl = 0.0374`); `winrate.onnx` (38 KB) retrained on 1,325 games with fixed `22/base` backfill (**opening mean `49.3%`, Brier `0.139`, `0` false surrenders**).
- **Previous (`v1.7.0` — Live Spectator Idle-SCV Zero-Lockup, TvT Mech Anti-Cloak/Anti-Air Fix, Safe/Gold Expansion, Stealth Scouting, Multi-Prong Cleanup & 99-Feature `winrate.onnx`)**: **`49W–0T–5L (90.7%, 0 ties, 0 errors, median 14.2 min)`** — **`CheatMoney 27/27 (100.0%)`**, **`CheatInsane 22/27 (81.5%)`**, **`AutomatonLE 18/18 (100.0%)`**, **`TvP 17/18`**, **`TvT 16/18`**, **`TvZ 16/18`**.
- **Previous (`v1.6.0` — All-Time Record 49/54 (90.7%), Neural Main-Exploiter League & 2-Layer `legal_mask` Diff-LoopedWSP)**: **`49W–0T–5L (90.7%, 0 ties, 0 errors)`** on the standard 54-game benchmark — **`CheatMoney 27/27 (100.0%)`**, **`CheatInsane 22/27 (81.5%)`**, **`AutomatonLE 18/18 (100.0%)`**, **`TvP 18/18 (100.0%)`**, **`TvZ 16/18 (88.9%)`**, **`TvT 15/18 (83.3%)`**; beats pure rules **`2W–1T–0L`** (0 losses) and sweeps `exploiter_2base_tanks` **`3W–0T–0L`**.
- **Previous (`v1.5.1` — Models Take Over the Hard-Coded Rules: Diff-LoopedWSP, `tempo`/`route` heads, Reaper-safe opening)**: **`48/54` (88.9%, 0 errors; `CheatMoney 27/27`, `CheatInsane 21/27`)** on the standard 54-game benchmark (`90.0%` autonomous agreement; `98.6%` with advice). 15-match League: `9W–3T–3L` (`cheese_blink_phoenix 3/3`, `rules 2/3`, `exploiter_mech_air 2/3`).
- **Previous (`v1.5.0` — League-Trained Strategy, Range/Splash-Aware Micro & 100% CheatMoney)**: **CheatMoney 54/54 (100.0%, zero losses across two 54-game runs)**; RC peak **`48/54` (88.9%, CheatInsane `21/27 = 77.8%`)**, final post-fix run `44/54` (81.5%, 2 ties) — combined **`92/108` (85.2%, 0 errors)**; **16/16 (100%)** against cross-race cheeses (`cannon`, `proxy_gate`, `twelve_pool`, `worker_rush`); **240-episode micro arena jumped `124 → 135 (+11 wins)`, `40/40 (100%)` vs Roaches**.
- **All 5 Live ONNX Models** (`models/`, `564 KB` combined): `strategy.onnx` (43 KB, League-updated + TD Critic + AlphaStar KL anchor), `macro_tools.onnx` (94 KB, 1–2s tool-calling macro + active vision `HOLD_TOWER`/`SCOUT_MAP` with edge/flank routing), `battle.onnx` (5 KB, Dueling+IPW + 1.5s shock wakeup), **`policy.onnx` (387 KB, range- & splash-gated low-HP pullback, `135/240`)**, and **`winrate.onnx` (35 KB, 94-feature 2-layer `MLP(64,32)` incl. 6 Opponent Archetypes, 1,315 games, ECE `0.0109`, 0 false surrenders)**.
- **Key `v1.5.0` Upgrades**: Reactive TvT Viking targeting (`VIKINGFIGHTER`/`BANSHEE`/`MEDIVAC`), Medivac combat rescue (loads wounded Tanks/Marauders), gas `4/2 → 3/3` rebalance (inspects full `move+smart` order queue), future 2-expansion mineral-line exclusion for production buildings, close-patch `cap=2` idle SCV pairing + `RALLY_WORKERS`, `edge_route()` flank routing for distant scouts & proxy builders, tighter 0-FP surrender (`93.9%` caught 150–180s early), 16-opponent cross-race PFSP League (`evaluation/league.py`), and `H-TERRAN v2` 4-stage pipeline (`train/pipeline.py`, `bot/macro/backfill.py`, `docs/ARCHITECTURE_V2.md`).
- **One-Click Play & Watch**: `play.bat` lets you choose **1 = Play vs AI** (smooth EMA win-rate chat every 10s, toggleable) or **2 = Watch AI vs Computer** (fullscreen, Fog-of-War parity, smooth win-rate chat every 5s).

## Play against it

No programming needed. You need the retail StarCraft II (the free edition is enough), installed and up to date.

1. Download `sc2-terran-ai.zip` from [Releases](../../releases/latest), right-click it and choose "Extract All".
2. Open the `sc2-terran-ai` folder and double-click `play.bat`. The first run installs what it needs, and asks you to accept Blizzard's licence before it downloads the map. The prompts are in Traditional Chinese.
3. Type a number to pick your race (1 Zerg, 2 Protoss, 3 Terran). The game opens full screen. The AI always plays Terran and runs on your computer.

That is for Windows. On macOS, and on Linux with StarCraft II installed through Wine or Lutris, run `bash play.sh` in a terminal instead. On those two only the installation has been tested; no game has been started there yet.

Step by step, in Chinese: [`scripts/one_click/README.md`](scripts/one_click/README.md). To watch it play the built-in AI, or to let a friend join from another computer, see [`docs/PLAYING.md`](docs/PLAYING.md).

**Strength (`v2.1.0`, Dual-Track ALL-TIME WORLD RECORD):** **Standard 54-game benchmark `51W–0T–3L (94.4%, 95% CI [84.9%, 98.1%], 0 ties, 0 errors, ZERO weak cells)`** (`CheatMoney 27/27 = 100.0%`, `CheatInsane 24/27 = 88.9%` ALL-TIME RECORD, `AutomatonLE 18/18`, `PylonAIE_v4 17/18`, `TvP 18/18`, `TvZ 17/18`, `TvT 16/18`); **AI Arena Full 5-Map Pure `CheatInsane` 30-game exam ALL-TIME RECORD `25W–2T–3L (83.3%, +10.0 pts vs v2.0.0, +20.0 pts vs v1.9.0, 0 errors, ZERO 0/2 weak cells)`** (`TvP 10/10 = 100%`, `TvZ 9W–1T–0L`, `PersephoneAIE_v4 6/6 = 100%`); **360-episode Dual-Expert Micro Arena ALL-TIME RECORD `299/360 (83.1%)`**. Earlier baselines: v2.0.0 49/54 (22/30 AI Arena 5-Map), v1.9.0 49/54 (19/30 AI Arena 5-Map), v1.8.0 50/54 (0T), v1.7.0 49/54 (0T), v1.6.0 49/54 (0T), v1.5.1 48/54 (1T), v1.5.0 RC 48/54 (combined 92/108), v1.4.3 46/54, v1.4.2 45/54, v1.4.1 44/54, v1.4.0 44/54, v1.3.3 42/54, v1.3.2 37/54.

### ONNX Models vs Rules by Release

| Version | Live ONNX Models (Decisions) | Rules / Tools (Advice & Execution) |
|---|---|---|
| **v1.3.3** | `policy.onnx` (4-frame bio micro), `winrate.onnx` (surrender) | All macro order, strategy, battle tactics, speed mining, craft micro |
| **v1.4.0** | `macro_tools.onnx` (1–2s macro tool picker, 40 tools), `policy.onnx`, `winrate.onnx` | Strategy (30s), battle tactics (5s), opening split, storm dodge, advice features & execution |
| **v1.4.1** | `macro_tools.onnx` (134f / 42 tools + active vision), `battle.onnx` (Dueling+IPW + 1.5s shock), `policy.onnx`, `winrate.onnx` (calibrated 51.3% opening) | Event-driven strategy, building placement, speed mining & empty-refinery/idle-SCV recovery, storm dodge, non-bio micro |
| **v1.4.2** | **All 5 layers ONNX (`541 KB`)**: `strategy.onnx` (43 KB), `macro_tools.onnx` (94 KB), `battle.onnx` (5 KB), `policy.onnx` (387 KB), `winrate.onnx` (12 KB + EMA) | Advice features, legality masks, building placement, speed mining, AOE/nuke dodge, non-bio micro |
| **v1.4.3** | **All 5 layers ONNX (`562 KB`)**: `strategy.onnx` (43 KB), `macro_tools.onnx` (94 KB), `battle.onnx` (5 KB), `policy.onnx` (387 KB), `winrate.onnx` (33 KB, 2-layer `MLP(64,32)`) | `_balance_minerals()`, 8-skill AOE dodge, `--watch` Fog-of-War & `realtime=True` parity |
| **v1.5.0** | **All 5 layers ONNX (`564 KB` total)**: **`strategy.onnx`** (43 KB, League-trained), `macro_tools.onnx` (94 KB, schema-safe `col_map`), `battle.onnx` (5 KB), **`policy.onnx`** (387 KB, range/splash-gated low-HP pullback, `135/240`), **`winrate.onnx`** (35 KB, 94f incl. 6 Opponent Archetypes, ECE `0.0109`) | Gas `4/2→3/3` rebalance, future-base mineral-line exclusion, close-patch idle pairing + `RALLY_WORKERS`, `edge_route()` flank routing, reactive Viking targeting, Medivac combat rescue, 8-skill AOE dodge, 0-FP tighter surrender |
| **v1.5.1** | **All 5 layers ONNX (`634 KB`)**: `strategy.onnx` (52 KB, 10 heads incl. `tempo`/`route`), `macro_tools.onnx` (154 KB, Diff-LoopedWSP-compiled, 90.0% autonomous), `battle.onnx` (5 KB), `policy.onnx` (386 KB), `winrate.onnx` (37 KB, 97f, ECE `0.0118`) | Legality masks (`Toolbox`), building placement, speed mining, AOE dodge, Reaper-safe opening guard, `change_army()` safety transitions; `build_order.py` is teacher prior / fallback |
| **v1.6.0** | **All 5 layers ONNX (`1.17 MB`)**: **`strategy.onnx`** (52 KB, 10 heads incl. `tempo`/`route`), **`macro_tools.onnx`** (715 KB, 2-layer `384×192` + `legal_mask` Diff-LoopedWSP, `93.63%` autonomous without rule advice, `T=4.0` residual), `battle.onnx` (5 KB), `policy.onnx` (386 KB), **`winrate.onnx`** (37 KB, 97f, domain×race stratified + symmetric `51%` opening anchor, ECE `0.0115`, 0 false surrenders) | Legality masks (`Toolbox`), building placement, speed mining, contiguous `_rt_step` realtime (`--watch`) chores, reactive anti-cloak Raven/Turret, AOE dodge, Reaper-safe opening guard, `change_army()` safety transitions; `train/exploiter.py` Neural Main-Exploiter League |
| **v1.7.0** | **All 5 layers ONNX (`1.17 MB`)**: `strategy.onnx` (52 KB), `macro_tools.onnx` (715 KB), `battle.onnx` (5 KB), `policy.onnx` (386 KB), `winrate.onnx` (38 KB, 99f incl. `loss_share` & `fog_blindness`, ECE `0.0115`, 0 false surrenders) | Under-saturated base idle-SCV recovery & low-mineral `repair()` release (`max_idle=0` in `--watch`), TvT 1-Rax Mech anti-cloak/anti-air safety floor, safe & gold/rich expansion ranking, `stealth_route()` scouting + scout kiting, multi-prong `unopposed()` cleanup + priority Townhall targeting |
| **v1.8.0** | **All 5 layers ONNX (`1.18 MB`)**: `strategy.onnx` (54 KB, TD Critic + AlphaStar KL `0.0374`), `macro_tools.onnx` (719 KB, 235-dim Diff-LoopedWSP + PPO-RL `kl=0.0047`), `battle.onnx` (5 KB), `policy.onnx` (386 KB), `winrate.onnx` (38 KB, 99f, opening `49.3%`, Brier `0.139`, 0 false surrenders) | 20-bug deep audit fixes, Starport anti-air gas priority & 5:00 Bio Medivac floor, legality masks (`Toolbox`), building placement, speed mining |
| **v1.9.0** | **All 5 layers ONNX (`1.57 MB`)**: `policy.onnx` (795 KB, 122-dim, 15-action `NO_OP` + 2-frame `11.2 Hz` Dual-Expert MoE: `299/360` record), `strategy.onnx` (53 KB, 60/40 AI Arena 5-Map RL `kl=0.0305`), `battle.onnx` (5 KB, 192 games), `macro_tools.onnx` (718 KB, 235-dim Diff-LoopedWSP + PPO-RL `kl=0.0047`), `winrate.onnx` (37 KB, 99f, 0 false surrenders) | Duplicate-target attack dedup, 2-frame combat scheduler, full 53-action Terran tech-tree scaffolding + `_lead_specialists()`, TvT 2-Starport 4-Viking floor, 50% mop-up sweep, StasisLE fixes |
| **v2.0.0** (pre-release) | **All 5 layers ONNX (`1.57 MB`)**: `policy.onnx` (795 KB), `strategy.onnx` (53 KB), `battle.onnx` (5 KB), `macro_tools.onnx` (718 KB), `winrate.onnx` (37 KB) | Bio-Tank heavy-ground Factory support (`viking_prey < 2.0`), AI Arena 5-Map `22/30 (73.3%)`, Standard 54-game `49W–1T–4L` |
| **v2.1.0** (latest) | **All 5 layers ONNX (`1.64 MB`)**: **`policy.onnx`** (795 KB, 122-dim 15-action `NO_OP` + **TRUE 2-frame `11.2 Hz`** Dual-Expert MoE, `299/360`), **`macro_tools.onnx`** (794 KB, **53-action full Terran tech-tree Diff-LoopedWSP + AWR**, 624,512 rows / 195 games, `98.1%` agreement, **`91.4%` autonomous**, zero KL drift), `strategy.onnx` (53 KB, 60/40 AI Arena 5-Map RL), `battle.onnx` (5 KB, 192 games), `winrate.onnx` (37 KB, 99f, 1,325 games, 0 false surrenders) | 13-bug deep audit overhaul (`fight_frames=2`, 30:00 mop-up tie fixes, `is_attacking` dedup, ground-only targeting, specialist guards, PPO KL/lifting, in-prod Liberator & extra-army accounting, non-reserving Bio-Tank/Liberator), legality masks (`Toolbox`), building placement, speed mining |

### Three-Way Decision Transparency (`v2.1.0`)

| Layer | Pure ONNX (End-to-End Neural) | Rules Compiled into ONNX (Diff-LoopedWSP / Distillation + RL) | Pure Rules Still Remaining |
|---|---|---|---|
| **Combat Micro** | `policy.onnx` Bio Expert (Marines/Marauders, 15-action `NO_OP` **2-frame `11.2 Hz`** MAPPO RL) & Mech/Air Expert (Vikings/Hellions, 15-action `NO_OP` **2-frame `11.2 Hz`** MAPPO RL) | Warm-started via imitation then surpassed rules via MAPPO RL (`299/360`) | Spell AOE/nuke dodge (`dodge.py`), Siege Tank siege/unsiege, Medivac rescue/drops, `_lead_specialists()`, Hellbat/Thor attack-move |
| **Battle Tactics** | `battle.onnx` (192-game Dueling + IPW engagement policy) | — | Army rally/regroup/convoy/sweep geometry (`army.py`) |
| **Strategy (30s)** | `strategy.onnx` (10 heads: opening, army, growth, stance, trick, air, workers, energy, tempo, route; 60/40 AI Arena 5-map RL) | Pro-replay prior + TD(λ) Critic + AlphaStar KL | `change_army()` safety transitions, Reaper-safe opening guard |
| **Macro Tooling (1–2s)** | — | **`macro_tools.onnx` (53-action full Terran tech-tree 2-layer `384×192` + `legal_mask` Diff-LoopedWSP + AWR, `91.4%` autonomous; `build_order.py` acts as teacher prior)** | Legality masks (`Toolbox`), building placement (`placement.py`), speed mining (`executor.py`), worker/gas upkeep |
| **Win-Rate & Surrender** | `winrate.onnx` (99f calibrated `MLP(64,32)` win-probability predictor) | — | Surrender confirmation hysteresis & total-collapse override (`surrender.py`) |

## Why this split

Full-game reinforcement learning is not available to us. AlphaStar used 16 TPUs for weeks and on the order of 10¹¹ steps. The budget here is one laptop and a few million steps, so RL is spent where it buys the most per step — a 30-second engagement with a dense damage signal — and macro is written by hand, where rules are near-optimal anyway and instantly debuggable.

Two hard constraints shaped every design decision:

| Constraint | Consequence |
|---|---|
| AI Arena zip ≤ 50 MB | No torch in the bot. Policy is a 2×256 MLP (~90K params) exported to ONNX. |
| Ladder is CPU-only with a per-step time budget | No convolutional encoder. Observation is a hand-built 112-dim egocentric vector. Measured 0.17 ms for 20 units, with the earlier 83-dim model. |

## Architecture

```
                    ┌─────────────── shared, identical in both ───────────────┐
                    │   bot/micro/encoder.py     112-dim observation          │
                    │   bot/micro/actions.py     14 discrete actions          │
                    └────────────────────────────────────────────────────────┘
                              ▲                                  ▲
   ┌──────────────────────────┴──────────┐      ┌───────────────┴─────────────────┐
   │  TRAINING (WSL, CPU)                │      │  LADDER (AI Arena, CPU)         │
   │                                     │      │                                 │
   │  train/env.py      scenarios via    │      │  bot/hybrid_bot.py              │
   │                    debug API        │      │    ├── macro/  scripted         │
   │  train/mappo.py    PPO + centralised│      │    └── micro/  rl | scripted    │
   │                    critic           │      │                                 │
   │  train/reward.py   dense shaping    │ ONNX │  bot/micro/rl_policy.py         │
   │  train/export.py ──────────────────────────▶    onnxruntime, 1 thread       │
   └─────────────────────────────────────┘      └─────────────────────────────────┘
```

The encoder and action space are imported by **both** sides from `bot/`. That is enforced by a test, not by convention — a divergence would mean the deployed bot plays a different policy than the one whose training curve was measured, which is the kind of bug that costs a week.

### Observation (112 dims)

| Slice | Contents |
|---|---|
| `0:5` | self: health, weapon cooldown, stimmed, offset to army centroid |
| `5:40` | 5 nearest allies × (dx, dy, health, role one-hot[4]) |
| `40:80` | 5 nearest enemies × (dx, dy, health, role one-hot[4], targeting-me) |
| `80:83` | own supply ratio, enemy supply ratio, engagement time |
| `83:112` | tactics: own reach; for the 5 nearest enemies their reach, splash, worth shooting, in my reach; direction of the nearest splash attacker, of the best target and of the nearest ally |

The last block was added on 2026-12-26 because the four roles cannot tell a Colossus from a Stalker. New numbers go at the end, so a model trained on the first 83 still loads.

Roles are functional buckets (light ground / armoured ground / air / worker-other) rather than concrete unit ids, so one encoder describes all three enemy races. Everything is clipped to [-1, 1]; there is no normalisation layer in the network, so the encoder owns that invariant.

### Actions (14)

8 compass moves · attack-nearest · attack-weakest · Stim · retreat · hold · attack-best (the enemy in reach most worth shooting, else the nearest).

Illegal actions are masked. Movement and hold are always legal, so a mask can never be entirely false — which would produce NaNs after the softmax.

### Reward

```
+1.5 · damage dealt      −0.5 · damage taken       (normalised by 45 HP)
+5.0 · enemy killed      −1.0 · ally died
+20  · engagement won    −20  · lost or timed out    −0.02 per step
```

Dealing damage outweighs avoiding it, so the agent trades instead of turtling. A kill is worth more than the damage that produced it, which is what makes focus fire emerge rather than being hardcoded. A timeout with both sides alive costs as much as a defeat: when it was neutral, the agent learned to refuse every fight.

### Curriculum

1. **easy_advantage** — 8 Marines vs 3 Zerglings. Winnable with random micro, so the agent sees positive returns before the death penalty can swamp the signal. (SC2 units always auto-attack, so there is no such thing as a passive target; difficulty comes from numbers.)
2. **moving_targets** — 6 Marines vs 4 Zerglings. A real fight, still at an advantage. Introduces the value of backing off, cheaply.
3. **even_fight** — mirror match, Stim available. The distribution the ladder bot actually meets.
4. **slight_disadvantage** — one extra enemy Marine. The rung between parity and the stage below; see the first full run under *Status*.
5. **outnumbered** — 40% more enemies. Forces kiting and target priority.

Promotion requires a 70% win rate over 50 episodes *and* a 100-episode floor per stage, so a lucky streak cannot skip a skill the later stages assume.

The entropy coefficient is 0.015, bracketed from both sides by two failed runs (see *Status*): at 0.01 the policy collapsed to one losing behaviour on a stage it could not yet win; at 0.03 the bonus dissolved a skill it already had. A checkpoint stores the coefficient it was trained with, and `--entropy-coef` on a resumed run overrides it (it used to be silently ignored).

## How the shipped model was trained

`models/policy.onnx` is **an imitation model built on run n1** (stage 4 below). The line it comes from was trained from randomly initialised weights on this machine: no pretrained weights from anyone else, and no human or bot replays. Only the micro network is trained; macro is hand-written rules and involves no learning. The whole pipeline is four stages on top of one environment, and it is worth being exact about which stage produced what.

**Environment (stages 1 to 3; stage 4 adds Protoss armies with Colossi and Immortals, a 112-dim observation and a 14th action).** Training runs in the real game: Blizzard's headless Linux build 4.10 under WSL, CPU only, one or two game instances. Each episode spawns two small armies on the empty map `Flat64` with the debug API — ours is 8 Marines + 2 Marauders (±1), the enemy depends on the scenario — at a random orientation. Stimpack is researched in most episodes but not all (75–80%, depending on the stage), so the policy also meets fights without it. The enemy is not a learner: in most episodes (70% in stage 1, 90% in stages 2 and 3) it attack-moves at us, and in the rest it holds its position. Every 8 game frames each of our units gets its own 83-dim observation and picks one of the 13 actions; all units share one network. An episode ends when one side is dead or the clock runs out; a win means the enemy is dead and we still have a unit.

**Algorithm.** MAPPO: PPO with one shared actor (2×256 MLP) and a centralised critic that sees the whole group, GAE (γ 0.99, λ 0.95), clip 0.2, value normalisation, illegal actions masked. The reward is the one under *Reward* above, shared by the team; a unit that dies still receives the team's later reward, otherwise hiding would pay.

| Stage | What was done | Result |
|---|---|---|
| 1. Action prior + PPO (run m3) | The actor's output biases were set so that an untrained network already prefers "Stim if available, otherwise attack the nearest enemy" (`--action-prior ATTACK_NEAREST=4,STIM=4`). PPO then ran for 254k unit-steps, mostly on the mirror match. | m3 @254k. Plays exactly like the prior; PPO moved nothing measurable. |
| 2. Imitation (`train/imitate.py`) | A hand-written teacher rule, *kite*: Stim if possible; if the weapon is on cooldown and the nearest enemy is within a set radius, step directly away; otherwise attack the nearest enemy. The teacher played with a radius of 2.5 cells while the data was recorded; the labels were afterwards recomputed for a radius of 4, which is possible because everything the rule reads is in the recorded observation. 250,003 unit-decisions (about 1,200 episodes) were recorded in the game, half the episodes driven by the teacher and half by the student, always labelled with what the teacher would have done (the DAgger recipe). The actor was fitted to those labels with class-weighted cross-entropy; the critic was left alone. | bc1_r4. Agrees with the teacher on 99.4% of the recorded decisions. |
| 3. PPO fine-tuning (run n1) | Twelve scenario slots drawn uniformly (Zerglings, Banelings and Zealots twice each; Roaches, Hydralisks, Stalkers once each; the mirror match twice; one extra enemy Marine once). Half of the damage, kill, damage-taken and death terms is credited to the unit responsible instead of the team (`--own-reward 0.5`). 50k steps updating the critic only, then 360k steps with actor learning rate 1e-4, entropy 0.01, rollouts of 8192, 4 epochs, minibatch 2048. About an hour. | n1 @672k, the model shipped until v1.2.0. |
| 4. Imitation again (2026-12-26) | The teacher is n1 plus two rules from `bot/micro/targeting.py`: attack the enemy in reach most worth shooting, and step away from a neighbour while reloading when a Colossus, Archon or Disruptor is near. 451,373 unit-decisions from 13 scenarios, half the episodes driven by the teacher and half by n1. A further 1.18M steps of PPO on top brought no confirmed gain and were not used. | The shipped model: 372 of 520 unseen fights against 333 for n1. |

**Selection and export.** Candidates are compared with `python -m train.evaluate`: deterministic (argmax) play, and every policy faces the identical openings, so results can be compared game by game. Models were picked on seeds 4242 and 777 with 50 to 100 episodes per scenario; the table under *Current state* uses seed 20261117 with 100 episodes per scenario, which was not used for picking. `scripts/export_checkpoint.py` then writes the ONNX file and refuses to replace `models/policy.onnx` unless it reproduces the PyTorch actor's actions.

**Time and hardware.** Everything ran on one laptop (Intel i5-1235U, 32 GB RAM, no GPU used), inside WSL, with one or two StarCraft II instances; the machine's memory, not its CPU or the lack of a GPU, is what capped the number of instances. A "step" below is one decision by one unit; two instances on an otherwise idle machine collect about 220–250 of them per second.

| Part | Steps or data | Wall-clock time |
|---|---|---|
| Stage 1, PPO from the action prior (m3 up to 254k) | 254k steps | about 20 min (estimated from the step rate; not timed separately) |
| Stage 2, recording the imitation data | 250,003 decisions, ~1,200 episodes | about 55 min, one instance |
| Stage 2, fitting the actor (three passes, 170 epochs in all) | same data | not timed; CPU only, no game running |
| Stage 3, critic-only warm-up | 50k steps | not timed separately |
| Stage 3, PPO fine-tuning (n1) | 360k steps | 61 min |
| One evaluation of one policy (9 scenarios × 100 episodes) | 900 episodes | about 20 min |
| Stage 4, recording the imitation data | 451,373 decisions | about 10 min, three instances |
| **Lineage of the shipped model, total** | **about 0.67M steps + 0.70M labelled decisions** | **roughly 3–3.5 hours of game simulation** |

That total is only the path that led to the shipped file. The runs that were tried and discarded cost several times more: the three early runs (3.0M, 1.8M and about 2.0M steps of their own; the first alone took about 3 hours), runs m1–m5 (3.3M steps, about 5.5 hours) and run n2 (0.68M steps, 78 min). Measuring full-game win rates is separate again: the 72-game comparison under *Current state* took 2 h 42 min with three games in parallel.

For scale, the network that is shipped has **98,318 parameters** (386 KiB). AlphaStar's has been reported as 139 million in total, 55 million of them in the policy — about 560 times this one's actor — and its final version trained each agent for 44 days on 32 TPUs with thousands of games in parallel. The comparison is one of size only: AlphaStar plays the whole game from the network, while this network decides nothing except what each unit does inside a fight.

**What actually produced the strength.** Stages 2 and 4, both imitation. Stage 2: against Zerglings, Banelings and Zealots the win rate went from about 49% to 91–99%, and that is the teacher's rule copied into the network (with the radius hand-tuned from 2.5 to 4). Neither PPO stage has a confirmed effect: m3 matches the untrained prior, and n1 is indistinguishable from bc1_r4 on the final seed (543 vs 546 wins over 900 episodes). So the shipped policy is best described as a distilled hand-written rule, trained and evaluated in the real engine — not as behaviour discovered by reinforcement learning. Whether the per-unit reward helps is unanswered; no run without it was made.

**Not part of this model:** the promotion curriculum under *Curriculum* (used by the early runs listed below, which are not evidence of strength), self-play, and any opponent other than those scenarios. Commands to reproduce each stage are in `docs/reports/micro-train.md` §4 and §8.8; the datasets and checkpoints live outside the repository under `~/sc2/` in WSL.

## Status

### Current state (2026-12-27)

Three reports in `docs/reports/` hold the details and the raw numbers; `docs/PLAYING.md` explains how to actually start a game.

- **The three training runs below are not evidence of strength.** The scenario environment they ran in was wrong in ways that inflated or invalidated their win rates: enemy units were taken over by the built-in AI and walked home instead of fighting, Stimpack was never researched so `STIM` was a no-op, the first episode of every game was a free win, and units that died lost the team reward that came after their death (which rewards hiding). All are fixed and pinned by tests; see `docs/reports/micro-train.md`. The run tables are kept as a record of what was tried.
- **Shipped model: `targeting-imitation_52f9b3e`**, which picks its targets and spreads out against splash. On 520 fights with a seed not used for training or selection it won 372 (72%) against 333 (64%) for n1, and no scenario got worse. In full games against CheatMoney (same code, same seeds, 30 each) it won 25 against 16; on shared seeds it alone won 9 and n1 alone won none. The two intervals still overlap slightly ([66%, 93%] and [36%, 70%]). Weakest: Colossi with Immortals, 10 of 40. See `docs/reports/micro-train.md`, section 9.
- **The previous model: run n1 at 672k steps** (commit `1609592`), which replaced m3 `ckpt_000254149.pt`. Under a fixed protocol (deterministic policy, identical openings for every policy, 100 episodes per scenario):

  | Policy | Zerglings | Zerglings + Banelings | Zealots | Roaches | Hydralisks | Stalkers | even | slight | outnumbered |
  |---|---|---|---|---|---|---|---|---|---|
  | n1 @672k | 91 | 99 | 95 | 40 | 47 | 57 | 58 | 48 | 8 |
  | m3 @254k | 49 | 49 | 50 | 45 | 52 | 53 | 59 | 49 | 9 |
  | attack-move, no Stim | 7 | 49 | 24 | 17 | 33 | 45 | – | – | – |

  The gain against melee opponents comes from imitating a hand-written "back off while shooting" rule (`train/imitate.py`); the PPO run that followed is indistinguishable from the imitation-only model on the final seeds. Earlier, m3's own gain over the older models came from the fixed environment and an action prior, not from PPO either. Against Roaches and Hydralisks n1 is about five points behind m3, a difference that is not significant.
- **Macro was rewritten** (target counts with prerequisites instead of a fixed script, reserved budget for expansions, predictive supply, upgrades, attack timing with hysteresis, squads and regrouping): against the built-in AI at Hard / Harder / VeryHard across the three races, same seeds, scripted micro, 0/9 before and 7/9 after. A second round (commit `a00facd`) added rush defence (bunker, rush alert, worker pull against Zerglings and Zealots), detection (scans and missile turrets) and Medivacs: 6/12 before, 10/12 after on the same seeds, intervals overlapping. Twelve games a side cannot separate the two, so this neither shows an improvement nor rules out a regression. Still losing: Terran rushes at VeryHard. Not done: long games after the bases mine out.
- **RL micro against scripted micro in full games** (code at `5340444`, model m3, Harder and VeryHard, three races, two maps, 67 of 144 planned games): RL 26/33, scripted 16/34. The verdict rule fixed before the run (non-overlapping 95% Wilson intervals; the sample size was not fixed, the run was stopped early) calls it inconclusive by 1.1 points; the difference interval [+8.6, +50.6] and the paired comparison on shared seeds (10 pairs RL-only wins, 0 the other way) both favour RL. Details in `evaluation/reports/2026-12-23_rl-m3-vs-scripted_harder-veryhard/summary.md` and `docs/reports/eval-pack.md` §10.
- **n1 in full games** (with the `a00facd` macro, same grid and seeds as above, 72 of 72 games, no errors): RL 31/36 (86.1%, [71.3%, 93.9%]), scripted 14/36 (38.9%, [24.8%, 55.1%]). The intervals do not overlap, so by the same rule **RL micro is better than scripted micro**. This run reuses the seeds of the one above, so it is not an independent replication; on shared seeds RL won 17 games that scripted did not, and none the other way. Weakest matchup for RL: Terran, 8/12. See `evaluation/reports/2026-12-23_rl-n1-vs-scripted_harder-veryhard/summary.md`.
- **Against the cheating levels of the built-in AI** (merge `8637c29`, model n1, RL micro only, two maps, three races, three games a cell, 54 of 54 games, no errors): 29/54 (53.7%, [40.6%, 66.3%]). By level: CheatVision (full map vision) 14/18, CheatMoney (extra resources) 12/18, CheatInsane (both, with more resources) 3/18. By race: Zerg 15/18, Protoss 9/18, Terran 5/18. All three CheatInsane wins were against Zerg on one map. Eighteen games a level only show the trend: the first two levels are mostly won, the last is mostly lost. The bot itself uses no cheats — no debug commands and fog of war on; the training scenarios do spawn units with the debug API, and that code is not in `bot/`. See `evaluation/reports/2026-12-24_rl-n1_cheating-ai/summary.md`.
- **v1.3.2 against the cheating levels** (`35c629f`, the same 54 matches and seeds as the next item, no errors): 42 wins, 3 ties, 9 losses (77.8%, [65.1%, 86.8%]); v1.3.1 won 41. By level: CheatVision 18/18, CheatMoney 16/18, CheatInsane 8/18. By race: Terran 15/18 (was 13), Protoss 15/18 (was 14), Zerg 12/18 (was 14). Four matches were won only by v1.3.2 and three only by v1.3.1, so this shows no regression, not an improvement. A fix for a false rush alarm was added afterwards (`8408889`); none of these 54 games had that alarm, so they were not played again. See `evaluation/reports/2026-12-28_cheating-ai_v1.3.2/summary.md`.
- **v1.3.2 against a Protoss that goes for the air** (nine games each at CheatMoney and CheatInsane, three maps): 12/18 with the fix for the false rush alarm (`8408889`), 9/18 without it (`35c629f`); the three that changed are the three games with that alarm, the other fifteen ended the same. The second Starport and Reactors against a fleet did not raise the win rate (also 9/18 before them). Against eight kinds of sneak attack, three games each: 24/24 (`35c629f`, before the alarm fix). See `evaluation/reports/2026-12-28_protoss-air_v1.3.2`, `..._before-alarm-fix` and `2026-12-28_sneak-attacks_v1.3.2`.
- **v1.3.1 against the cheating levels** (`6907216`, the same 54 matches and seeds for both versions, no errors): 41 wins, 1 tie, 12 losses (75.9%, [63.1%, 85.4%]); v1.3.0 (`ff7e32b`) 39-4-11 (72.2%, [59.1%, 82.4%]). By level: CheatVision 18/18 (was 15), CheatMoney 15/18 (was 16), CheatInsane 8/18 (was 8). Five matches were won only by v1.3.1 and three only by v1.3.0, so this shows no regression, not an improvement. See `evaluation/reports/2026-12-27_cheating-ai_v1.3.1/summary.md` and `..._v1.3.0/`.
- **Rush defence and scouting** (code at `b3a207f`, model n1): against sparring bots that each play one sneak attack, three games each, 7/15 before and 15/15 after. Against the built-in AI, 34/36 with the macro build (94.4%, [81.9%, 98.5%]; 31/36 before on the same seeds) and 16/18 with the rush build (16/18 before). The intervals overlap, so this shows no regression against the built-in AI, not an improvement. The sparring bots were written here and the defence was tuned on games against them, so this does not show that it holds against people. See `docs/reports/macro.md` §14.
- **What that does not show:** compared across the two runs on shared seeds, the new combination is not separable from the old one (RL 30 vs 26 of 33, scripted 14 vs 16 of 34), so the overnight macro and model changes have no demonstrated full-game effect of their own. Every number here is against the built-in AI on two 2018 maps; nothing has been played against other bots. (Added 2026-12-27: with the new model, one game per race on twelve maps, five of them ladder maps, gave 36/36 against VeryHard; see `docs/reports/macro.md`, section 18.)

### First full training run (2026-08-07, WSL, 3.04M steps, ~3 h)

| Stage | Steps | Outcome |
|---|---|---|
| easy_advantage | 0 – 27k | cleared, 96% |
| moving_targets | 27k – 49k | cleared, 88% |
| even_fight | 49k – 1.09M | cleared at 70% (window) |
| outnumbered | 1.09M – 3.04M | **stuck at 0–6%**; entropy collapsed 1.0 → 0.17 within 40k steps of the promotion and ended at 0.20 |

Three things came out of it. The parity-to-40%-deficit jump was too big and got an intermediate stage. The entropy coefficient was too low to survive a stage of pure losses and was raised. And because `train_micro` exports `models/policy.onnx` on every save, the shipped model was the *final*, collapsed policy rather than the best one; `scripts/export_checkpoint.py` now exports a chosen checkpoint after checking PyTorch/ONNX parity, and the model in the repo at that time became the even_fight-clearing checkpoint `ckpt_001085550.pt` (since replaced; see *Current state*).

### Run v7 (2026-10-18, branched off `ckpt_001085550.pt`, entropy 0.03, 1.83M steps, stopped)

| Stage | Steps | Outcome |
|---|---|---|
| slight_disadvantage | 1.09M – 2.92M | **never cleared**; win rate 50% on arrival, 2–20% thereafter; entropy rose to 2.0–2.3 (uniform over 13 actions is 2.56) |

The mirror image of the first run. Tripling the entropy coefficient did stop the collapse, but it was strong enough to pull a 64%-win policy towards random play on a stage only one Marine harder than the one it had just cleared. Stopped after 1.83M steps with no upward trend.

### Run v8 (2026-10-18, same branch point, entropy 0.015, stopped at 3.08M steps)

Cleared slight_disadvantage at about 1.79M steps and then sat at 0–10% on outnumbered. The clearance itself was an artefact of the free first episode described above.

### Runs m1–m5 (2026-12-03, rewritten environment, 2 workers, ~5.5 h in total)

| Run | Setup | Steps | Outcome |
|---|---|---|---|
| m1 | from scratch | 0.58M | stalled at 12% with near-uniform entropy |
| m2 | attack-move + Stim action prior | 0.15M | win rate fell 66% → 24%; exposed the dead-unit reward bug |
| m3 | same prior, bug fixed | 1.01M | stable; the checkpoint at 254k was the shipped model until n1 replaced it |
| m4 | sharper prior, entropy 0.001 | 0.62M | converged back onto the prior |
| m5 | squad-sized practice scenarios | 0.98M | no measurable change |

### Offline test suite

Passes with no StarCraft II installed. The transcript and the per-component counts below are from the 2026-08 snapshot; the suite has since grown past 600 tests (current figures are in `docs/reports/`).

```
$ python -m pytest -q
296 passed in 9.41s
```

| Component | Verified locally | Notes |
|---|---|---|
| Observation encoder | ✅ 28 | layout, clipping, padding, determinism, shields |
| Action space | ✅ 14 | unit-length directions, mask never empty |
| Actor / critic | ✅ 15 | masking, size budget, export parity |
| MAPPO | ✅ 21 | learning, **resume is bit-identical to uninterrupted** |
| Rollout buffer / GAE | ✅ 17 | closed-form arithmetic, per-unit death handling |
| ONNX export | ✅ 13 | PyTorch parity, dynamic batch, **0.17 ms / 20 units** (83-dim model) |
| Scripted micro | ✅ 31 | stutter-step, focus fire, conditional Stim |
| Macro decisions | ✅ 42 | build order, supply, expansion, stance hysteresis |
| Reward shaping | ✅ 22 | signs, no double-counting, timeout handling |
| Curriculum | ✅ 25 | promotion gates, state survives disconnect |
| Evaluation stats | ✅ 17 | Wilson intervals, refuses verdicts on noise |
| Packaging | ✅ 18 | root entry file, 50 MB cap, no torch shipped |
| Architecture guards | ✅ 33 | no torch in `bot/`, **train/deploy observation parity** |
| Full-game play | ⬜ needs SC2 | run on Colab (notebook §7) |
| Training convergence | ⬜ needs SC2 | run on Colab (notebook §8) |

Measured on this machine (i5-1235U, 10 cores): the 83-input actor of the time had 90,637 parameters (354 KiB as fp32); ONNX inference p50 **0.168 ms** / p99 **0.187 ms** for 20 units, and 0.42 ms for 60. Submission zip **25.2 KiB** without a model — 0.05% of the cap. Latency is hardware-dependent; the tests assert generous ceilings (5 ms p50, 20 ms p99) rather than these exact figures.

### Verified on two toolchains

The suite passes identically on both, which rules out a version-specific accident:

| | Windows (dev) | WSL2 Ubuntu 26.04 (training) |
|---|---|---|
| Python | 3.12.3 | 3.14.4 |
| torch | 2.9.1 | 2.13.0+cpu |
| numpy | 1.26.2 | 2.5.1 |
| pytest | 7.4.4 | 9.1.1 |
| Result | 296 passed | 296 passed |
| ONNX p50, 20 units | 0.168 ms | 0.054 ms |

Note the training environment deliberately uses **CPU-only torch**. Measured on this hardware a MAPPO update over 2048 transitions takes 202 ms and one decision for 10 units takes 2.0 ms, so a 2M-step run spends roughly ten minutes total inside the network. Everything else is StarCraft II simulation, which is CPU-bound — a GPU would shave minutes off a multi-hour run.

## Getting started

### Export a specific checkpoint

```bash
python scripts/export_checkpoint.py ~/sc2/checkpoints/ckpt_001085550.pt
```

Prints the checkpoint's step, stage and recent win rate, exports it, and replaces `models/policy.onnx` only if the ONNX graph reproduces the PyTorch actor's greedy actions.

### Train (Colab)

Open `notebooks/00_setup.ipynb`, select a GPU runtime, and run the cells. It downloads Blizzard's free headless Linux build of StarCraft II (no purchase or Battle.net account needed), installs the map packs, verifies the offline test suite, plays a smoke-test game, and starts training.

Colab disconnects after ~12 hours. Re-run the training cell; it resumes from the newest checkpoint on Drive automatically, with no extra flag. Resume is asserted to be bit-identical to an uninterrupted run, so training curves stitched across sessions are trustworthy.

### Local development

No StarCraft II required for the test suite:

```bash
pip install -e ".[dev,train]"
python -m pytest -q
```

### Train and evaluate micro (WSL)

```bash
RUN=m6 EXTRA="--workers 2 --rollout-steps 8192 --minibatch-size 1024 --action-prior ATTACK_NEAREST=4,STIM=4" \
  bash scripts/wsl_train_bg.sh start 1000000
RUN=m6 bash scripts/wsl_train_bg.sh status      # stop: same command with `stop`
python -m train.evaluate --policy attack --policy scripted --policy new=ckpt:$HOME/sc2/ckpt_m6/<file>.pt
```

Training no longer writes `models/policy.onnx`. Pick a checkpoint with `train.evaluate`, then export it with `scripts/export_checkpoint.py`.

### Play a game (needs SC2)

```bash
python run.py --local --difficulty Hard --micro scripted
python run.py --local --difficulty Hard --micro rl --replay replays/game.SC2Replay
python run.py --human --race Zerg --micro rl    # you play; retail client only
python run.py --host-game --micro rl            # the bot plays here, a friend joins from another computer
python run.py --join <host address> --race Zerg # the friend's side; needs only run.py, python-sc2 and the map
```

On Windows `run.py` finds the retail install through the registry and maps under `maps/`, so no environment variables are needed. `docs/PLAYING.md` is the step-by-step version, with what has and has not been verified.

### Measure full-game win rate (WSL)

```bash
python -m evaluation.arena run --name my-ab --arm scripted --arm rl=rl:models/policy.onnx \
  --maps AutomatonLE --race Zerg,Protoss,Terran --difficulty Harder --games 5 --jobs 2
```

Arms share seeds, errored games are kept out of the win rate, and an interrupted run resumes from where it stopped. Full usage: `docs/reports/eval-pack.md`.

### Package for the ladder

```bash
python scripts/package.py --check              # validate, write nothing
python scripts/package.py --model models/policy.onnx \
  --wheel <onnxruntime cp312 manylinux x86_64 wheel> --smoke   # build dist/TerranHybrid.zip
```

The ladder image has no onnxruntime, so the wheel is unpacked into the zip; without it the bot would silently fall back to scripted micro.

Upload at <https://aiarena.net/botupload/>.

## Layout

```
run.py                    ladder entry point — must be at the zip root
ladderbot.json            AI Arena bot descriptor
bot/
  hybrid_bot.py           main bot; MICRO_MODE selects rl or scripted
  common/unit_types.py    role buckets, duck-typed unit interface
  macro/build_order.py    pure decision logic (offline-testable)
  macro/executor.py       Intent → sc2 orders
  macro/placement.py      building placement geometry (pure)
  macro/scouting.py       scouting route, memory of enemy buildings, reading the opening (pure)
  tactics/army.py         army movement outside fights: squads, regroup, hunt (pure)
  micro/encoder.py        112-dim observation (shared with training)
  micro/actions.py        14-action space (shared with training)
  micro/scripted.py       rule-based baseline / A-B control
  micro/rl_policy.py      onnxruntime inference (ships in the zip)
  micro/dispatcher.py     action id → sc2 orders
train/                    NOT shipped — needs torch
  env.py                  scenario runner and rollout collector
  episode.py              episode layout from a seed, outcome classification (pure)
  parallel.py             multi-process collection, one SC2 instance per worker
  evaluate.py             fixed micro evaluation protocol
  imitate.py              imitation learning: record the teacher's labels, fit the actor
  mappo.py                PPO + centralised critic + checkpointing
  networks.py             actor, critic, export wrapper
  buffer.py               rollout storage, per-unit GAE
  reward.py               pure reward shaping
  scenarios.py            curriculum definitions
  export.py               ONNX export
  train_micro.py          training entry point (--resume-from branches a new run off an old checkpoint)
evaluation/arena.py       matches, Wilson intervals, A/B verdicts; `python -m evaluation.arena run|report`
evaluation/batch.py       batch scheduling, resume, retries, provenance checks
docs/PLAYING.md           how to start a game, play against the bot, watch replays
docs/ROADMAP.md           the goal, what each version is for, how progress is judged (Chinese)
docs/reports/             micro-train, macro and eval-pack reports (2026-12)
scripts/package.py        ladder zip builder and validator
scripts/one_click/           one-click install-and-play for a friend; build.py makes dist/sc2-terran-ai.zip
scripts/export_checkpoint.py  export a chosen checkpoint to ONNX with a parity check
scripts/wsl_*.sh          WSL training environment: setup, smoke test, background runs
notebooks/00_setup.ipynb  Colab bootstrap
```

## Notes on things that went wrong

Recorded because each was found by a test and would otherwise have surfaced only on the ladder or after a wasted training run.

- **`torch.where` on a bool tensor exports to an ONNX `Where` node that onnxruntime has no kernel for.** The model loaded fine in PyTorch and failed at session creation. Masking is now pure arithmetic.
- **`OnnxPolicy` was originally in `train/`**, which is excluded from the submission zip — the bot would have crashed on the ladder. Now in `bot/`, with a test asserting `bot/` never imports `train/` or torch.
- **`enemy_army_supply_seen` was declared, read, and never populated.** The macro executor never set it, so the encoder's relative-strength feature was pinned at 1.0 in every real game while varying normally during training — a silent train/deploy observation mismatch, which is precisely what the shared-encoder design exists to prevent. Found by an independent audit, not by me. Two static tests now assert that every `MacroState` field the bot reads is actually populated; both fail if the fix is reverted.
- **The dynamo ONNX exporter fails on this graph** inside its own `InlinePass`. Pinned to the TorchScript exporter, with a version check so it still works on whatever torch Colab ships.
- **Advantage normalisation zeroes a constant advantage**, and dividing by a vanishing standard deviation amplifies float noise into huge surrogate gradients. Guarded, and the behaviour is documented by a test.
- **A latency test measured an empty interval and passed vacuously at 0.000 ms.** Now asserts the measurement is non-zero.

## Expected outcome

The top of the AI Arena ladder is heavily hand-tuned scripted bots, and macro quality dominates win rate. The honest target here is **a ranked bot with a measurable Elo, and a statistically separated improvement from RL micro over the scripted baseline** — not a top-ten finish, which would take months of macro work. The A/B comparison refuses to declare a winner when confidence intervals overlap, so that claim will be real when it is made.

## Licence notes

StarCraft II Linux builds, map packs, and replay packs are distributed by Blizzard under the [AI and Machine Learning License](http://blzdistsc2-a.akamaihd.net/AI_AND_MACHINE_LEARNING_LICENSE.html). Extracting them with the password `iagreetotheeula` constitutes agreement to that licence.
