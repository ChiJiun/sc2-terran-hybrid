# Evaluation: cheatmoney-tanks_11637ea

Generated 2026-12-26T00:57:37+00:00. 30/30 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Terran, Protoss, Zerg, difficulty CheatMoney, build Macro
- Maps: AutomatonLE, KairosJunctionLE
- Games per (arm, map, race, difficulty) cell: 5
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `None`, bot hash `57c291e9dfe2`, from `/home/user/sc2/eval_snapshots/11637ea`
- Arms:
  - `tanks`: micro=rl, model `/home/user/sc2/eval_models/n1_94b2def.onnx` (sha256 `eb74a55822f8`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `tanks` | 18/30 | 60.0% | [42.3%, 75.4%] | 3 | 0 | 18.3 min |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Protoss/CheatMoney | `tanks` | 2/5 | 40.0% | [11.8%, 76.9%] | 1 | 0 |
| AutomatonLE vs Terran/CheatMoney | `tanks` | 4/5 | 80.0% | [37.6%, 96.4%] | 0 | 0 |
| AutomatonLE vs Zerg/CheatMoney | `tanks` | 4/5 | 80.0% | [37.6%, 96.4%] | 1 | 0 |
| KairosJunctionLE vs Protoss/CheatMoney | `tanks` | 3/5 | 60.0% | [23.1%, 88.2%] | 0 | 0 |
| KairosJunctionLE vs Terran/CheatMoney | `tanks` | 1/5 | 20.0% | [3.6%, 62.4%] | 1 | 0 |
| KairosJunctionLE vs Zerg/CheatMoney | `tanks` | 4/5 | 80.0% | [37.6%, 96.4%] | 0 | 0 |
