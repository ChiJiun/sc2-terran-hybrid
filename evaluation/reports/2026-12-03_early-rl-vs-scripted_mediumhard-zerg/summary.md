# Evaluation: 2026-12-03_early-rl-vs-scripted_mediumhard-zerg

Generated 2026-12-03T17:48:31+00:00. 60/60 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Zerg, difficulty MediumHard, build Macro
- Maps: AutomatonLE, KairosJunctionLE
- Games per (arm, map, race, difficulty) cell: 10
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `107e08a8b467d6de2108c993faf5db068c8109a1`, bot hash `b607d75f39bc`, from `/home/user/sc2/eval_snapshots/107e08a`
- Arms:
  - `scripted`: micro=scripted
  - `even1085`: micro=rl, model `/home/user/sc2/eval_models/rl_even_1085550.onnx` (sha256 `495d810cd2b3`)
  - `v8slight`: micro=rl, model `/home/user/sc2/eval_models/rl_v8slight_1793547.onnx` (sha256 `813c79d01cf5`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `scripted` | 8/20 | 40.0% | [21.9%, 61.3%] | 2 | 0 | 15.4 min |
| `even1085` | 2/20 | 10.0% | [2.8%, 30.1%] | 10 | 0 | 27.3 min |
| `v8slight` | 7/20 | 35.0% | [18.1%, 56.7%] | 2 | 0 | 17.3 min |

## Comparisons

Verdict rule: an arm is called better only when the two 95% Wilson intervals do not overlap (conservative). The difference interval (Newcombe) is supplementary.

| A | B | A − B | 95% CI of difference | Verdict |
|---|---|---|---|---|
| `even1085` | `scripted` | -30.0 pts | [-52.5, -2.9] | inconclusive -- confidence intervals overlap, play more games |
| `v8slight` | `scripted` | -5.0 pts | [-32.2, +23.3] | inconclusive -- confidence intervals overlap, play more games |
| `v8slight` | `even1085` | +25.0 pts | [-1.3, +47.9] | inconclusive -- confidence intervals overlap, play more games |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Zerg/MediumHard | `even1085` | 1/10 | 10.0% | [1.8%, 40.4%] | 5 | 0 |
| AutomatonLE vs Zerg/MediumHard | `scripted` | 2/10 | 20.0% | [5.7%, 51.0%] | 1 | 0 |
| AutomatonLE vs Zerg/MediumHard | `v8slight` | 3/10 | 30.0% | [10.8%, 60.3%] | 2 | 0 |
| KairosJunctionLE vs Zerg/MediumHard | `even1085` | 1/10 | 10.0% | [1.8%, 40.4%] | 5 | 0 |
| KairosJunctionLE vs Zerg/MediumHard | `scripted` | 6/10 | 60.0% | [31.3%, 83.2%] | 1 | 0 |
| KairosJunctionLE vs Zerg/MediumHard | `v8slight` | 4/10 | 40.0% | [16.8%, 68.7%] | 0 | 0 |
