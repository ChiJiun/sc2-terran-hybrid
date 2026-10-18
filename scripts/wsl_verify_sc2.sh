#!/usr/bin/env bash
# Verify a StarCraft II install is complete and usable before spending time on a
# game that would fail at launch. Checks the three things that actually go wrong:
# a missing binary, a binary without the execute bit (zipfile extraction drops
# POSIX permissions), and an empty Maps directory.
set -u

SC2="${SC2PATH:-$HOME/sc2/StarCraftII}"
VENV="${SC2_VENV:-$HOME/sc2/venv}"

echo "=== install root ==="
if [ -d "$SC2" ]; then
  echo "  $SC2  ($(du -sh "$SC2" 2>/dev/null | cut -f1))"
else
  echo "  MISSING: $SC2"
  exit 1
fi

echo "=== versions ==="
ls "$SC2/Versions" 2>/dev/null | head -5 || echo "  no Versions directory"

echo "=== binary ==="
found=0
while IFS= read -r b; do
  found=1
  echo "  path:       $b"
  echo "  executable: $([ -x "$b" ] && echo yes || echo 'NO -- needs chmod +x')"
  echo "  size:       $(du -h "$b" 2>/dev/null | cut -f1)"
done < <(find "$SC2/Versions" -name 'SC2_x64' 2>/dev/null)
[ "$found" -eq 1 ] || echo "  MISSING"

echo "=== maps ==="
count=$(find "$SC2/Maps" -name '*.SC2Map' 2>/dev/null | wc -l)
echo "  count: $count"
find "$SC2/Maps" -name '*.SC2Map' 2>/dev/null | head -10 | sed 's|.*/|    |'

echo "=== shared libraries the binary needs ==="
# SC2 headless on a bare WSL image often lacks a few X/GL libs even though it
# never opens a window. Missing entries here are the usual cause of a launch
# that dies with no useful message.
b=$(find "$SC2/Versions" -name 'SC2_x64' 2>/dev/null | head -1)
if [ -n "$b" ]; then
  missing=$(ldd "$b" 2>/dev/null | grep 'not found' || true)
  if [ -n "$missing" ]; then
    echo "$missing" | sed 's/^/  /'
  else
    echo "  all resolved"
  fi
fi

echo "=== venv ==="
if [ -x "$VENV/bin/python" ]; then
  echo "  $("$VENV/bin/python" --version)"
  "$VENV/bin/python" -c "import sc2; print('  burnysc2 import: ok')" 2>&1 | tail -1
else
  echo "  MISSING: $VENV"
fi
