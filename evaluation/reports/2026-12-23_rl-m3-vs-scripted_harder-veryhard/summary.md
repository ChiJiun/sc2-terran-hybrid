# Evaluation: 2026-12-23_rl-m3-vs-scripted_harder-veryhard

Generated 2026-12-23T00:17:22+00:00. 67/144 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Zerg, Terran, Protoss, difficulty Harder, VeryHard, build Macro
- Maps: AutomatonLE, KairosJunctionLE
- Games per (arm, map, race, difficulty) cell: 6
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `5340444c70b90477eeb8671420abb30636d3b63c`, bot hash `40f47aeacc4a`, from `/home/user/sc2/eval_snapshots/5340444`
- Arms:
  - `scripted`: micro=scripted
  - `rl`: micro=rl, model `/home/user/sc2/eval_models/m3_254k_5340444.onnx` (sha256 `7be733f0f1ba`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `scripted` | 16/34 | 47.1% | [31.5%, 63.3%] | 0 | 0 | 16.1 min |
| `rl` | 26/33 | 78.8% | [62.2%, 89.3%] | 2 | 0 | 12.9 min |

## Comparisons

Verdict rule: an arm is called better only when the two 95% Wilson intervals do not overlap (conservative). The difference interval (Newcombe) is supplementary.

| A | B | A − B | 95% CI of difference | Verdict |
|---|---|---|---|---|
| `rl` | `scripted` | +31.7 pts | [+8.6, +50.6] | inconclusive -- confidence intervals overlap, play more games |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Protoss/Harder | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Protoss/Harder | `scripted` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| AutomatonLE vs Protoss/VeryHard | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Protoss/VeryHard | `scripted` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| AutomatonLE vs Terran/Harder | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Terran/Harder | `scripted` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| AutomatonLE vs Terran/VeryHard | `rl` | 2/3 | 66.7% | [20.8%, 93.9%] | 1 | 0 |
| AutomatonLE vs Terran/VeryHard | `scripted` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| AutomatonLE vs Zerg/Harder | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/Harder | `scripted` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/VeryHard | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/VeryHard | `scripted` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Protoss/Harder | `rl` | 2/2 | 100.0% | [34.2%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Protoss/Harder | `scripted` | 0/2 | 0.0% | [0.0%, 65.8%] | 0 | 0 |
| KairosJunctionLE vs Protoss/VeryHard | `rl` | 1/2 | 50.0% | [9.5%, 90.5%] | 1 | 0 |
| KairosJunctionLE vs Protoss/VeryHard | `scripted` | 1/2 | 50.0% | [9.5%, 90.5%] | 0 | 0 |
| KairosJunctionLE vs Terran/Harder | `rl` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| KairosJunctionLE vs Terran/Harder | `scripted` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| KairosJunctionLE vs Terran/VeryHard | `rl` | 1/2 | 50.0% | [9.5%, 90.5%] | 0 | 0 |
| KairosJunctionLE vs Terran/VeryHard | `scripted` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| KairosJunctionLE vs Zerg/Harder | `rl` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| KairosJunctionLE vs Zerg/Harder | `scripted` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| KairosJunctionLE vs Zerg/VeryHard | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Zerg/VeryHard | `scripted` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
