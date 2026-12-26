# Evaluation: micro-models_52f9b3e

Generated 2026-12-26T22:05:22+00:00. 60/60 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Terran, Protoss, Zerg, difficulty CheatMoney, build Macro
- Maps: AutomatonLE, KairosJunctionLE
- Games per (arm, map, race, difficulty) cell: 5
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `None`, bot hash `f07b7273c955`, from `/home/user/sc2/eval_snapshots/52f9b3e`
- Arms:
  - `now`: micro=rl, model `/home/user/sc2/eval_models/n1_94b2def.onnx` (sha256 `eb74a55822f8`)
  - `new`: micro=rl, model `/home/user/sc2/eval_models/targeting-imitation_52f9b3e.onnx` (sha256 `650521b8c073`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `now` | 16/30 | 53.3% | [36.1%, 69.8%] | 6 | 0 | 18.6 min |
| `new` | 25/30 | 83.3% | [66.4%, 92.7%] | 2 | 0 | 15.5 min |

## Comparisons

Verdict rule: an arm is called better only when the two 95% Wilson intervals do not overlap (conservative). The difference interval (Newcombe) is supplementary.

| A | B | A − B | 95% CI of difference | Verdict |
|---|---|---|---|---|
| `new` | `now` | +30.0 pts | [+6.4, +49.6] | inconclusive -- confidence intervals overlap, play more games |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Protoss/CheatMoney | `new` | 3/5 | 60.0% | [23.1%, 88.2%] | 1 | 0 |
| AutomatonLE vs Protoss/CheatMoney | `now` | 2/5 | 40.0% | [11.8%, 76.9%] | 0 | 0 |
| AutomatonLE vs Terran/CheatMoney | `new` | 5/5 | 100.0% | [56.6%, 100.0%] | 0 | 0 |
| AutomatonLE vs Terran/CheatMoney | `now` | 3/5 | 60.0% | [23.1%, 88.2%] | 2 | 0 |
| AutomatonLE vs Zerg/CheatMoney | `new` | 4/5 | 80.0% | [37.6%, 96.4%] | 1 | 0 |
| AutomatonLE vs Zerg/CheatMoney | `now` | 4/5 | 80.0% | [37.6%, 96.4%] | 1 | 0 |
| KairosJunctionLE vs Protoss/CheatMoney | `new` | 5/5 | 100.0% | [56.6%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Protoss/CheatMoney | `now` | 2/5 | 40.0% | [11.8%, 76.9%] | 0 | 0 |
| KairosJunctionLE vs Terran/CheatMoney | `new` | 3/5 | 60.0% | [23.1%, 88.2%] | 0 | 0 |
| KairosJunctionLE vs Terran/CheatMoney | `now` | 1/5 | 20.0% | [3.6%, 62.4%] | 2 | 0 |
| KairosJunctionLE vs Zerg/CheatMoney | `new` | 5/5 | 100.0% | [56.6%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Zerg/CheatMoney | `now` | 4/5 | 80.0% | [37.6%, 96.4%] | 1 | 0 |
