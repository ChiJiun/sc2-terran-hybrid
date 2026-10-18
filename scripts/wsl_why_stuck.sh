#!/usr/bin/env bash
# Why did initialisation never finish? Show the newest training log and probe
# whether debug_create_unit can actually place units where we asked.
set -u

PREFIX="${SC2_PREFIX:-$HOME/sc2}"
LATEST=$(ls -t "$PREFIX"/*.log 2>/dev/null | head -1)

echo "=== newest log: ${LATEST:-none} ==="
[ -n "$LATEST" ] && tail -20 "$LATEST"

echo
echo "=== debug / placement complaints ==="
[ -n "$LATEST" ] && (grep -inE 'debug|invalid|cannot place|unbuildable|error' "$LATEST" | tail -8 || echo "  none")

echo
echo "=== all logs ==="
ls -t "$PREFIX"/*.log 2>/dev/null | sed 's|.*/|  |'
