# Evaluation: cheat-benchmark_6907216

Generated 2026-12-27T16:16:02+00:00. 54/54 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Terran, Protoss, Zerg, difficulty CheatVision, CheatMoney, CheatInsane, build RandomBuild
- Maps: AutomatonLE, KairosJunctionLE
- Games per (arm, map, race, difficulty) cell: 3
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `None`, bot hash `aee4f0559c24`, from `/home/user/sc2/eval_snapshots/6907216`
- Arms:
  - `auto`: micro=rl, model `/home/user/sc2/eval_snapshots/6907216/models/policy.onnx` (sha256 `650521b8c073`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `auto` | 41/54 | 75.9% | [63.1%, 85.4%] | 1 | 0 | 14.1 min |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Protoss/CheatInsane | `auto` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| AutomatonLE vs Protoss/CheatMoney | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Protoss/CheatVision | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Terran/CheatInsane | `auto` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| AutomatonLE vs Terran/CheatMoney | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Terran/CheatVision | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/CheatInsane | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/CheatMoney | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/CheatVision | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Protoss/CheatInsane | `auto` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| KairosJunctionLE vs Protoss/CheatMoney | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Protoss/CheatVision | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Terran/CheatInsane | `auto` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| KairosJunctionLE vs Terran/CheatMoney | `auto` | 2/3 | 66.7% | [20.8%, 93.9%] | 1 | 0 |
| KairosJunctionLE vs Terran/CheatVision | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Zerg/CheatInsane | `auto` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| KairosJunctionLE vs Zerg/CheatMoney | `auto` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| KairosJunctionLE vs Zerg/CheatVision | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
