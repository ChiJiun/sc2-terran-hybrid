# Evaluation: 2026-11-17_scripted_difficulty-check

Generated 2026-11-17T13:07:31+00:00. 6/6 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Zerg, difficulty Medium, Hard, VeryHard, build Macro
- Maps: AutomatonLE
- Games per (arm, map, race, difficulty) cell: 2
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `107e08a8b467d6de2108c993faf5db068c8109a1`, bot hash `b607d75f39bc`, from `/home/user/sc2/eval_snapshots/107e08a`
- Arms:
  - `scripted`: micro=scripted

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `scripted` | 2/6 | 33.3% | [9.7%, 70.0%] | 0 | 0 | 15.5 min |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Zerg/Hard | `scripted` | 0/2 | 0.0% | [0.0%, 65.8%] | 0 | 0 |
| AutomatonLE vs Zerg/Medium | `scripted` | 2/2 | 100.0% | [34.2%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/VeryHard | `scripted` | 0/2 | 0.0% | [0.0%, 65.8%] | 0 | 0 |
