#!/usr/bin/env bash
# Launch micro training.
#
# Environment notes, both learned the hard way on this machine:
#   SC2_WSL_DETECT=0  python-sc2 otherwise sees WSL and tries to launch the
#                     *Windows* client through powershell.exe.
#   maps vs Maps      the game resolves its map root lowercase; see
#                     wsl_fix_maps.sh.
#
# Usage:
#   bash wsl_train.sh                 # short shakedown run
#   STEPS=2000000 bash wsl_train.sh   # a real session
set -u

PREFIX="${SC2_PREFIX:-$HOME/sc2}"
export SC2PATH="$PREFIX/StarCraftII"
export SC2_WSL_DETECT=0

PYTHON="$PREFIX/venv/bin/python"
PROJECT="${PROJECT_DIR:-/mnt/c/Users/USER/sc2-terran-hybrid}"

STEPS="${STEPS:-20000}"
MAP="${MAP:-Flat64}"
CKPT="${CKPT:-$PREFIX/checkpoints}"
LIMIT="${LIMIT:-600}"
LOG="${LOG:-$PREFIX/train.log}"
EXTRA="${EXTRA:-}"

cd "$PROJECT"
mkdir -p "$CKPT"

echo "steps=$STEPS map=$MAP timeout=${LIMIT}s"
echo "checkpoints: $CKPT"
echo "log:         $LOG"
echo "---"

set +e
timeout --signal=INT "$LIMIT" \
  "$PYTHON" -m train.train_micro \
    --steps "$STEPS" \
    --checkpoint-dir "$CKPT" \
    --map "$MAP" \
    ${EXPORT:+--export "$EXPORT"} \
    $EXTRA > "$LOG" 2>&1
status=$?
set -e

echo "exit status: $status"
case "$status" in
  0)   echo "verdict: finished" ;;
  124) echo "verdict: hit the ${LIMIT}s wall-clock limit" ;;
  *)   echo "verdict: FAILED" ;;
esac

echo "--- last 40 lines ---"
tail -40 "$LOG"

echo "--- tracebacks ---"
if grep -q 'Traceback' "$LOG"; then
  grep -A 20 'Traceback (most recent call last)' "$LOG" | head -60
else
  echo "  none"
fi

echo "--- artifacts ---"
ls -la "$CKPT" 2>/dev/null | tail -5
ls -la "$PROJECT/models" 2>/dev/null | tail -3 || echo "  no models/ directory yet"
