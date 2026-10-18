#!/usr/bin/env bash
# Start a long training run in the background, detached from this shell.
#
# nohup + setsid so the run survives the shell that launched it closing, which
# matters because a full curriculum takes hours and the launching terminal
# should not have to stay open.
#
# Usage:
#   bash wsl_train_bg.sh start [STEPS]
#   bash wsl_train_bg.sh status
#   bash wsl_train_bg.sh stop
set -u

PREFIX="${SC2_PREFIX:-$HOME/sc2}"
export SC2PATH="$PREFIX/StarCraftII"
export SC2_WSL_DETECT=0

PYTHON="$PREFIX/venv/bin/python"
PROJECT="${PROJECT_DIR:-/mnt/c/Users/USER/sc2-terran-hybrid}"
CKPT="$PREFIX/checkpoints"
LOG="$PREFIX/train_full.log"
PIDFILE="$PREFIX/train.pid"

cmd="${1:-status}"
steps="${2:-2000000}"

case "$cmd" in
  start)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "already running as PID $(cat "$PIDFILE")"
      exit 1
    fi
    mkdir -p "$CKPT"
    cd "$PROJECT"
    # -u because Python buffers stdout when it is a file rather than a terminal.
    # Without it the progress lines sit in a buffer for minutes and the run looks
    # stalled even while checkpoints are being written.
    setsid nohup "$PYTHON" -u -m train.train_micro \
      --steps "$steps" \
      --checkpoint-dir "$CKPT" \
      --map Flat64 \
      --export models/policy.onnx \
      >> "$LOG" 2>&1 &
    echo $! > "$PIDFILE"
    sleep 12
    echo "started PID $(cat "$PIDFILE"), target ${steps} steps"
    echo "log: $LOG"
    echo "--- first lines ---"
    tail -6 "$LOG"
    ;;

  status)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "running as PID $(cat "$PIDFILE")"
    else
      echo "not running"
    fi
    echo "--- latest progress ---"
    grep -E '^step ' "$LOG" 2>/dev/null | tail -6 || echo "  no progress lines yet"
    echo "--- curriculum ---"
    grep -E 'advanced to' "$LOG" 2>/dev/null | tail -4 || echo "  still on the first stage"
    echo "--- checkpoints ---"
    ls -1t "$CKPT"/ckpt_*.pt 2>/dev/null | head -3 | sed 's|.*/|  |' || echo "  none yet"
    echo "--- errors ---"
    grep -cE 'Traceback|CRITICAL' "$LOG" 2>/dev/null | sed 's/^/  count: /'
    ;;

  stop)
    if [ -f "$PIDFILE" ]; then
      # SIGINT so the training loop's `finally: save()` runs and the newest
      # checkpoint is not lost.
      kill -INT "$(cat "$PIDFILE")" 2>/dev/null && echo "sent SIGINT, waiting for checkpoint..."
      sleep 8
      rm -f "$PIDFILE"
      tail -5 "$LOG"
    else
      echo "no pidfile"
    fi
    ;;

  *)
    echo "usage: $0 {start [steps]|status|stop}" >&2
    exit 2
    ;;
esac
