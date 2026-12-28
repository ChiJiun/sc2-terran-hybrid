# Evaluation: air-release_35c629f

Generated 2026-12-27T20:33:09+00:00. 18/18 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Protoss, difficulty CheatMoney, CheatInsane, build Air
- Maps: AutomatonLE, KairosJunctionLE, LeyLinesAIE_v3
- Games per (arm, map, race, difficulty) cell: 3
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `None`, bot hash `343943da689a`, from `/home/user/sc2/eval_snapshots/35c629f`
- Arms:
  - `auto`: micro=rl, model `/home/user/sc2/eval_snapshots/35c629f/models/policy.onnx` (sha256 `650521b8c073`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `auto` | 9/18 | 50.0% | [29.0%, 71.0%] | 0 | 0 | 12.9 min |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Protoss/CheatInsane | `auto` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| AutomatonLE vs Protoss/CheatMoney | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Protoss/CheatInsane | `auto` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| KairosJunctionLE vs Protoss/CheatMoney | `auto` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| LeyLinesAIE_v3 vs Protoss/CheatInsane | `auto` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| LeyLinesAIE_v3 vs Protoss/CheatMoney | `auto` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
