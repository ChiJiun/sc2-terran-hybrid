# Evaluation: cheatmoney-terran-standard_86e86c5

Generated 2026-12-26T02:31:21+00:00. 30/30 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Terran, difficulty CheatMoney, build Macro
- Maps: AutomatonLE, KairosJunctionLE
- Games per (arm, map, race, difficulty) cell: 15
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `None`, bot hash `f640d7bdbd6c`, from `/home/user/sc2/eval_snapshots/86e86c5`
- Arms:
  - `standard`: micro=rl, model `/home/user/sc2/eval_models/n1_94b2def.onnx` (sha256 `eb74a55822f8`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `standard` | 5/30 | 16.7% | [7.3%, 33.6%] | 4 | 0 | 16.3 min |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Terran/CheatMoney | `standard` | 5/15 | 33.3% | [15.2%, 58.3%] | 2 | 0 |
| KairosJunctionLE vs Terran/CheatMoney | `standard` | 0/15 | 0.0% | [0.0%, 20.4%] | 2 | 0 |
