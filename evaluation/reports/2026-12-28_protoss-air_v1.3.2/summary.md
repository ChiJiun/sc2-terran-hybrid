# Evaluation: air-alarm_8408889

Generated 2026-12-27T21:01:23+00:00. 18/18 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Protoss, difficulty CheatMoney, CheatInsane, build Air
- Maps: AutomatonLE, KairosJunctionLE, LeyLinesAIE_v3
- Games per (arm, map, race, difficulty) cell: 3
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `None`, bot hash `8fecf5e4cef7`, from `/home/user/sc2/eval_snapshots/8408889`
- Arms:
  - `auto`: micro=rl, model `/home/user/sc2/eval_snapshots/8408889/models/policy.onnx` (sha256 `650521b8c073`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `auto` | 12/18 | 66.7% | [43.7%, 83.7%] | 0 | 0 | 12.9 min |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Protoss/CheatInsane | `auto` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| AutomatonLE vs Protoss/CheatMoney | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Protoss/CheatInsane | `auto` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| KairosJunctionLE vs Protoss/CheatMoney | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| LeyLinesAIE_v3 vs Protoss/CheatInsane | `auto` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| LeyLinesAIE_v3 vs Protoss/CheatMoney | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
