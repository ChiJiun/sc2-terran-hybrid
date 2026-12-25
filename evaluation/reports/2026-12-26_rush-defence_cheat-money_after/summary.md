# Evaluation: cheatmoney-after_86e86c5

Generated 2026-12-25T22:31:38+00:00. 30/30 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Terran, Protoss, Zerg, difficulty CheatMoney, build Macro
- Maps: AutomatonLE, KairosJunctionLE
- Games per (arm, map, race, difficulty) cell: 5
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `None`, bot hash `f640d7bdbd6c`, from `/home/user/sc2/eval_snapshots/86e86c5`
- Arms:
  - `after`: micro=rl, model `/home/user/sc2/eval_models/n1_94b2def.onnx` (sha256 `eb74a55822f8`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `after` | 18/30 | 60.0% | [42.3%, 75.4%] | 1 | 0 | 15.5 min |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Protoss/CheatMoney | `after` | 2/5 | 40.0% | [11.8%, 76.9%] | 0 | 0 |
| AutomatonLE vs Terran/CheatMoney | `after` | 4/5 | 80.0% | [37.6%, 96.4%] | 0 | 0 |
| AutomatonLE vs Zerg/CheatMoney | `after` | 4/5 | 80.0% | [37.6%, 96.4%] | 0 | 0 |
| KairosJunctionLE vs Protoss/CheatMoney | `after` | 2/5 | 40.0% | [11.8%, 76.9%] | 1 | 0 |
| KairosJunctionLE vs Terran/CheatMoney | `after` | 2/5 | 40.0% | [11.8%, 76.9%] | 0 | 0 |
| KairosJunctionLE vs Zerg/CheatMoney | `after` | 4/5 | 80.0% | [37.6%, 96.4%] | 0 | 0 |
