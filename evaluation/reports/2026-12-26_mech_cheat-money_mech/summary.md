# Evaluation: cheatmoney-mech_11637ea

Generated 2026-12-26T00:53:05+00:00. 30/30 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Terran, Protoss, Zerg, difficulty CheatMoney, build Macro
- Maps: AutomatonLE, KairosJunctionLE
- Games per (arm, map, race, difficulty) cell: 5
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `None`, bot hash `57c291e9dfe2`, from `/home/user/sc2/eval_snapshots/11637ea`
- Arms:
  - `mech`: micro=rl, model `/home/user/sc2/eval_models/n1_94b2def.onnx` (sha256 `eb74a55822f8`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `mech` | 21/30 | 70.0% | [52.1%, 83.3%] | 4 | 0 | 16.0 min |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Protoss/CheatMoney | `mech` | 3/5 | 60.0% | [23.1%, 88.2%] | 0 | 0 |
| AutomatonLE vs Terran/CheatMoney | `mech` | 4/5 | 80.0% | [37.6%, 96.4%] | 1 | 0 |
| AutomatonLE vs Zerg/CheatMoney | `mech` | 4/5 | 80.0% | [37.6%, 96.4%] | 1 | 0 |
| KairosJunctionLE vs Protoss/CheatMoney | `mech` | 3/5 | 60.0% | [23.1%, 88.2%] | 1 | 0 |
| KairosJunctionLE vs Terran/CheatMoney | `mech` | 2/5 | 40.0% | [11.8%, 76.9%] | 1 | 0 |
| KairosJunctionLE vs Zerg/CheatMoney | `mech` | 5/5 | 100.0% | [56.6%, 100.0%] | 0 | 0 |
