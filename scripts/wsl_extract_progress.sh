#!/usr/bin/env bash
# Measure extraction throughput and estimate time remaining.
set -u

SC2="${SC2_PREFIX:-$HOME/sc2}/StarCraftII"
TARGET_MIB=3920   # uncompressed size of the 4.10 archive, approximately

start=$(du -sm "$SC2" 2>/dev/null | cut -f1)
echo "start:     ${start} MiB"
sleep 60
end=$(du -sm "$SC2" 2>/dev/null | cut -f1)
rate=$((end - start))

echo "after 60s: ${end} MiB"
echo "rate:      ${rate} MiB/min"

if [ "$rate" -gt 0 ]; then
  remaining=$(( (TARGET_MIB - end) / rate ))
  echo "remaining: ~${remaining} min  (~$((remaining / 60)) h $((remaining % 60)) m)"
else
  echo "rate is zero -- the process may be stalled or finished"
fi

echo "--- process still alive? ---"
pgrep -af setup_wsl | sed 's/^/  /' || echo "  no longer running"
