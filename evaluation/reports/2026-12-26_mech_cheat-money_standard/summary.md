# Evaluation: cheatmoney-standard_11637ea

Generated 2026-12-26T00:41:12+00:00. 30/30 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Terran, Protoss, Zerg, difficulty CheatMoney, build Macro
- Maps: AutomatonLE, KairosJunctionLE
- Games per (arm, map, race, difficulty) cell: 5
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `None`, bot hash `57c291e9dfe2`, from `/home/user/sc2/eval_snapshots/11637ea`
- Arms:
  - `standard`: micro=rl, model `/home/user/sc2/eval_models/n1_94b2def.onnx` (sha256 `eb74a55822f8`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `standard` | 15/30 | 50.0% | [33.2%, 66.8%] | 0 | 0 | 16.3 min |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Protoss/CheatMoney | `standard` | 2/5 | 40.0% | [11.8%, 76.9%] | 0 | 0 |
| AutomatonLE vs Terran/CheatMoney | `standard` | 2/5 | 40.0% | [11.8%, 76.9%] | 0 | 0 |
| AutomatonLE vs Zerg/CheatMoney | `standard` | 4/5 | 80.0% | [37.6%, 96.4%] | 0 | 0 |
| KairosJunctionLE vs Protoss/CheatMoney | `standard` | 2/5 | 40.0% | [11.8%, 76.9%] | 0 | 0 |
| KairosJunctionLE vs Terran/CheatMoney | `standard` | 0/5 | 0.0% | [0.0%, 43.4%] | 0 | 0 |
| KairosJunctionLE vs Zerg/CheatMoney | `standard` | 5/5 | 100.0% | [56.6%, 100.0%] | 0 | 0 |
