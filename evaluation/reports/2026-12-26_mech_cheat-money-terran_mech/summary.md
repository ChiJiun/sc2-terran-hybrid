# Evaluation: cheatmoney-terran-mech_11637ea

Generated 2026-12-26T02:55:12+00:00. 30/30 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Terran, difficulty CheatMoney, build Macro
- Maps: AutomatonLE, KairosJunctionLE
- Games per (arm, map, race, difficulty) cell: 15
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `None`, bot hash `57c291e9dfe2`, from `/home/user/sc2/eval_snapshots/11637ea`
- Arms:
  - `mech`: micro=rl, model `/home/user/sc2/eval_models/n1_94b2def.onnx` (sha256 `eb74a55822f8`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `mech` | 17/30 | 56.7% | [39.2%, 72.6%] | 5 | 0 | 22.6 min |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Terran/CheatMoney | `mech` | 13/15 | 86.7% | [62.1%, 96.3%] | 2 | 0 |
| KairosJunctionLE vs Terran/CheatMoney | `mech` | 4/15 | 26.7% | [10.9%, 52.0%] | 3 | 0 |
