#!/usr/bin/env bash
# Play one full game against the built-in AI.
#
# This is the first time bot/macro/executor.py, bot/micro/dispatcher.py and
# bot/hybrid_bot.py execute at all -- roughly 660 lines that the offline suite
# cannot reach because they call the StarCraft II API. Expect failures here; that
# is the point.
#
# Wrapped in `timeout` because a bot that never finishes a game is a normal early
# failure mode (it turtles, or the built-in AI stalls), and an unbounded hang is
# much harder to diagnose than a clean kill.
set -u

PREFIX="${SC2_PREFIX:-$HOME/sc2}"
export SC2PATH="$PREFIX/StarCraftII"

# Without this, python-sc2 sees WSL_DISTRO_NAME, decides we must want the
# *Windows* StarCraft II, and tries to launch it through powershell.exe -- which
# fails looking for a Support64 directory that only the Windows build has. We
# installed the headless Linux build, so WSL detection has to be turned off to
# get a native launch. The variable is python-sc2's own documented escape hatch
# (sc2/wsl.py: detect()).
export SC2_WSL_DETECT=0

PYTHON="$PREFIX/venv/bin/python"
PROJECT="${PROJECT_DIR:-/mnt/c/Users/USER/sc2-terran-hybrid}"

MAP="${MAP:-AutomatonLE}"
DIFFICULTY="${DIFFICULTY:-VeryEasy}"
RACE="${RACE:-Zerg}"
MICRO="${MICRO:-scripted}"
LIMIT="${LIMIT:-420}"      # seconds of wall clock
LOG="${LOG:-$PREFIX/smoke.log}"

cd "$PROJECT"

echo "map=$MAP difficulty=$DIFFICULTY race=$RACE micro=$MICRO timeout=${LIMIT}s"
echo "log: $LOG"
echo "---"

set +e
timeout --signal=INT "$LIMIT" \
  "$PYTHON" run.py --local --map "$MAP" --difficulty "$DIFFICULTY" \
    --race "$RACE" --micro "$MICRO" > "$LOG" 2>&1
status=$?
set -e

echo "exit status: $status"
case "$status" in
  0)   echo "verdict: game completed" ;;
  124) echo "verdict: TIMED OUT after ${LIMIT}s -- game never ended" ;;
  *)   echo "verdict: FAILED" ;;
esac

echo "--- last 60 lines of log ---"
tail -60 "$LOG"

echo "--- python tracebacks in log ---"
grep -n -A 12 'Traceback (most recent call last)' "$LOG" | head -60 || echo "  none"
