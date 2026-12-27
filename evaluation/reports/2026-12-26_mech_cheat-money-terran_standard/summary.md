# Evaluation: cheatmoney-terran-standard_11637ea

Generated 2026-12-26T02:25:04+00:00. 30/30 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Terran, difficulty CheatMoney, build Macro
- Maps: AutomatonLE, KairosJunctionLE
- Games per (arm, map, race, difficulty) cell: 15
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `None`, bot hash `57c291e9dfe2`, from `/home/user/sc2/eval_snapshots/11637ea`
- Arms:
  - `standard`: micro=rl, model `/home/user/sc2/eval_models/n1_94b2def.onnx` (sha256 `eb74a55822f8`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `standard` | 8/30 | 26.7% | [14.2%, 44.4%] | 0 | 0 | 15.9 min |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Terran/CheatMoney | `standard` | 6/15 | 40.0% | [19.8%, 64.3%] | 0 | 0 |
| KairosJunctionLE vs Terran/CheatMoney | `standard` | 2/15 | 13.3% | [3.7%, 37.9%] | 0 | 0 |
