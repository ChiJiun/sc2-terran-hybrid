# Evaluation: 2026-12-23_rl-n1-vs-scripted_harder-veryhard

Generated 2026-12-23T14:02:05+00:00. 72/72 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Zerg, Terran, Protoss, difficulty Harder, VeryHard, build Macro
- Maps: AutomatonLE, KairosJunctionLE
- Games per (arm, map, race, difficulty) cell: 3
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `80d7329caf7c67f095ee0f74dcc9cad18d07a50b`, bot hash `1889ecc40947`, from `/home/user/sc2/eval_snapshots/80d7329`
- Arms:
  - `scripted`: micro=scripted
  - `rl`: micro=rl, model `/home/user/sc2/eval_models/n1_80d7329.onnx` (sha256 `eb74a55822f8`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `scripted` | 14/36 | 38.9% | [24.8%, 55.1%] | 1 | 0 | 16.6 min |
| `rl` | 31/36 | 86.1% | [71.3%, 93.9%] | 1 | 0 | 12.3 min |

## Comparisons

Verdict rule: an arm is called better only when the two 95% Wilson intervals do not overlap (conservative). The difference interval (Newcombe) is supplementary.

| A | B | A − B | 95% CI of difference | Verdict |
|---|---|---|---|---|
| `rl` | `scripted` | +47.2 pts | [+25.3, +63.3] | rl is better |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Protoss/Harder | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Protoss/Harder | `scripted` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| AutomatonLE vs Protoss/VeryHard | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Protoss/VeryHard | `scripted` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| AutomatonLE vs Terran/Harder | `rl` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| AutomatonLE vs Terran/Harder | `scripted` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| AutomatonLE vs Terran/VeryHard | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Terran/VeryHard | `scripted` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| AutomatonLE vs Zerg/Harder | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/Harder | `scripted` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/VeryHard | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/VeryHard | `scripted` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Protoss/Harder | `rl` | 2/3 | 66.7% | [20.8%, 93.9%] | 1 | 0 |
| KairosJunctionLE vs Protoss/Harder | `scripted` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| KairosJunctionLE vs Protoss/VeryHard | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Protoss/VeryHard | `scripted` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| KairosJunctionLE vs Terran/Harder | `rl` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| KairosJunctionLE vs Terran/Harder | `scripted` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| KairosJunctionLE vs Terran/VeryHard | `rl` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| KairosJunctionLE vs Terran/VeryHard | `scripted` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| KairosJunctionLE vs Zerg/Harder | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Zerg/Harder | `scripted` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| KairosJunctionLE vs Zerg/VeryHard | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Zerg/VeryHard | `scripted` | 1/3 | 33.3% | [6.1%, 79.2%] | 1 | 0 |
