#!/usr/bin/env bash
# Why did the run stop, and what happened to the win rate?
set -u

PREFIX="${SC2_PREFIX:-$HOME/sc2}"
LOG="$PREFIX/train_full.log"
METRICS="$PREFIX/checkpoints/metrics.jsonl"

echo "=== how the run ended (last 25 lines) ==="
tail -25 "$LOG"

echo
echo "=== any errors / criticals ==="
grep -nE 'Traceback|CRITICAL|ERROR|Killed|MemoryError' "$LOG" | tail -10 || echo "  none"

echo
echo "=== win rate over time, sampled ==="
"$PREFIX/venv/bin/python" - <<'PY'
import json, os
from pathlib import Path

path = Path(os.environ["HOME"]) / "sc2/checkpoints/metrics.jsonl"
rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
print(f"  {len(rows)} update records")

# Print one row every N so the whole run fits on screen.
step = max(1, len(rows) // 25)
print(f"  {'step':>9} {'stage':<16} {'win':>6} {'entropy':>8} {'v_loss':>9} {'dealt':>8} {'taken':>8}")
for r in rows[::step]:
    print(
        f"  {r['step']:>9,} {r.get('stage_name',''):<16} "
        f"{r.get('win_rate',0):>6.1%} {r.get('entropy',0):>8.3f} "
        f"{r.get('value_loss',0):>9.3f} "
        f"{r.get('r_damage_dealt',0):>8.1f} {r.get('r_damage_taken',0):>8.1f}"
    )

# Peak versus final, per stage.
print("\n  per-stage best and last win rate:")
stages = {}
for r in rows:
    s = r.get("stage_name", "?")
    stages.setdefault(s, []).append(r.get("win_rate", 0.0))
for s, w in stages.items():
    print(f"    {s:<16} best={max(w):6.1%}  last={w[-1]:6.1%}  updates={len(w)}")
PY
