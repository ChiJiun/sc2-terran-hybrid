#!/usr/bin/env bash
# Finish the steps setup_wsl.sh did not reach.
#
# The original run died partway through because the script file was edited while
# bash was still executing it -- bash reads a script lazily, so changing it
# mid-flight shifts the byte offsets it resumes from. Extraction had already
# completed; everything after it had not.
set -euo pipefail

PREFIX="${SC2_PREFIX:-$HOME/sc2}"
SC2_DIR="$PREFIX/StarCraftII"

echo "=== granting execute permission on the game binary ==="
# ZipCrypto archives written on Windows carry no POSIX permission bits, so every
# file lands mode 644 and the binary cannot be launched.
count=0
while IFS= read -r b; do
  chmod +x "$b"
  echo "  chmod +x $b"
  count=$((count + 1))
done < <(find "$SC2_DIR/Versions" -name 'SC2_x64' 2>/dev/null)
[ "$count" -gt 0 ] || { echo "  no SC2_x64 found" >&2; exit 1; }

# Some builds ship helper binaries alongside; make those runnable too.
find "$SC2_DIR/Versions" -type f \( -name 'SC2*' -o -name '*.sh' \) \
  -exec chmod +x {} \; 2>/dev/null || true

echo "=== verifying ==="
b=$(find "$SC2_DIR/Versions" -name 'SC2_x64' | head -1)
echo "  executable: $([ -x "$b" ] && echo yes || echo NO)"

echo "=== maps available ==="
total=$(find "$SC2_DIR/Maps" -name '*.SC2Map' | wc -l)
echo "  total: $total"

echo "  maps this project needs:"
for want in Flat64 AutomatonLE AbyssalReefLE AcropolisLE Simple64; do
  hit=$(find "$SC2_DIR/Maps" -name "${want}.SC2Map" | head -1)
  printf '    %-16s %s\n' "$want" "${hit:-MISSING}"
done

echo "  all ladder-style maps present:"
find "$SC2_DIR/Maps" -name '*LE.SC2Map' | sed 's|.*/||; s|\.SC2Map||' | sort | tr '\n' ' ' | fold -s -w 100 | sed 's/^/    /'
echo
