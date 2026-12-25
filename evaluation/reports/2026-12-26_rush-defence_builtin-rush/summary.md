# Evaluation: vs-builtin-rush_b3a207f

Generated 2026-12-25T18:22:50+00:00. 18/18 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Zerg, Terran, Protoss, difficulty Harder, VeryHard, build Rush
- Maps: AutomatonLE
- Games per (arm, map, race, difficulty) cell: 3
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `None`, bot hash `2e89d2a93b10`, from `/home/user/sc2/eval_snapshots/b3a207f`
- Arms:
  - `rl`: micro=rl, model `/home/user/sc2/eval_models/n1_94b2def.onnx` (sha256 `eb74a55822f8`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `rl` | 16/18 | 88.9% | [67.2%, 96.9%] | 1 | 0 | 12.4 min |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Protoss/Harder | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Protoss/VeryHard | `rl` | 2/3 | 66.7% | [20.8%, 93.9%] | 1 | 0 |
| AutomatonLE vs Terran/Harder | `rl` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| AutomatonLE vs Terran/VeryHard | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/Harder | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/VeryHard | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
