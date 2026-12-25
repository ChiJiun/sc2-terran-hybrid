# Evaluation: 2026-12-24_rl-n1_cheating-ai

Generated 2026-12-24T18:29:08+00:00. 54/54 planned games finished, 0 errored.

## Setup

- Opponents: built-in AI, races Zerg, Terran, Protoss, difficulty CheatVision, CheatMoney, CheatInsane, build Macro
- Maps: AutomatonLE, KairosJunctionLE
- Games per (arm, map, race, difficulty) cell: 3
- Game time limit: 1800 game seconds (reaching it is a Tie, which counts as a non-win)
- Bot code: commit `8637c2936533fb6145eabc1f8b728d9f458f825c`, bot hash `e8b593859d7f`, from `/home/user/sc2/eval_snapshots/8637c29`
- Arms:
  - `rl`: micro=rl, model `/home/user/sc2/eval_models/n1_8637c29.onnx` (sha256 `eb74a55822f8`)

## Win rates

Errored games are excluded from the win rate and the interval; they are not losses.

| Arm | Wins / valid games | Win rate | 95% Wilson CI | Ties | Errored | Median length |
|---|---|---|---|---|---|---|
| `rl` | 29/54 | 53.7% | [40.6%, 66.3%] | 1 | 0 | 14.2 min |

## Per cell

| Cell | Arm | Wins / valid | Win rate | 95% CI | Ties | Errored |
|---|---|---|---|---|---|---|
| AutomatonLE vs Protoss/CheatInsane | `rl` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| AutomatonLE vs Protoss/CheatMoney | `rl` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| AutomatonLE vs Protoss/CheatVision | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Terran/CheatInsane | `rl` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| AutomatonLE vs Terran/CheatMoney | `rl` | 1/3 | 33.3% | [6.1%, 79.2%] | 1 | 0 |
| AutomatonLE vs Terran/CheatVision | `rl` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| AutomatonLE vs Zerg/CheatInsane | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/CheatMoney | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| AutomatonLE vs Zerg/CheatVision | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Protoss/CheatInsane | `rl` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| KairosJunctionLE vs Protoss/CheatMoney | `rl` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| KairosJunctionLE vs Protoss/CheatVision | `rl` | 2/3 | 66.7% | [20.8%, 93.9%] | 0 | 0 |
| KairosJunctionLE vs Terran/CheatInsane | `rl` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| KairosJunctionLE vs Terran/CheatMoney | `rl` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| KairosJunctionLE vs Terran/CheatVision | `rl` | 1/3 | 33.3% | [6.1%, 79.2%] | 0 | 0 |
| KairosJunctionLE vs Zerg/CheatInsane | `rl` | 0/3 | 0.0% | [0.0%, 56.2%] | 0 | 0 |
| KairosJunctionLE vs Zerg/CheatMoney | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
| KairosJunctionLE vs Zerg/CheatVision | `rl` | 3/3 | 100.0% | [43.8%, 100.0%] | 0 | 0 |
