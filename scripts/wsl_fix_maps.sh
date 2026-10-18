#!/usr/bin/env bash
# Reconcile the Maps directory casing.
#
# python-sc2 resolves the map root like this (sc2/paths.py):
#
#     if (BASE / "maps").exists():  MAPS = BASE / "maps"
#     else:                         MAPS = BASE / "Maps"
#
# The 4.10 Linux archive ships a lowercase "maps" directory, so on a
# case-sensitive filesystem that one wins -- while every map pack extracts into
# "Maps". The result is a game that launches fine and then cannot find any map.
#
# Fix: consolidate everything under the lowercase name python-sc2 checks first,
# leaving "Maps" as a symlink so anything hardcoding the capitalised path still
# works.
set -euo pipefail

SC2="${SC2PATH:-$HOME/sc2/StarCraftII}"
cd "$SC2"

echo "=== before ==="
for d in maps Maps; do
  if [ -L "$d" ]; then
    echo "  $d -> $(readlink "$d")  (symlink)"
  elif [ -d "$d" ]; then
    echo "  $d/  $(find "$d" -name '*.SC2Map' 2>/dev/null | wc -l) maps, $(ls "$d" | wc -l) entries"
  else
    echo "  $d: absent"
  fi
done

if [ -L maps ] || [ -L Maps ]; then
  echo "=== already reconciled, nothing to do ==="
else
  echo "=== consolidating into lowercase 'maps' ==="
  mkdir -p maps
  if [ -d Maps ]; then
    # -n so we never clobber an existing entry silently.
    find Maps -mindepth 1 -maxdepth 1 -exec mv -n {} maps/ \; 2>/dev/null || true
    rmdir Maps 2>/dev/null || rm -rf Maps
  fi
  ln -s maps Maps
  echo "  moved everything under maps/ and pointed Maps -> maps"
fi

echo "=== after ==="
echo "  maps entries:   $(ls maps | tr '\n' ' ')"
echo "  total .SC2Map:  $(find maps/ -name '*.SC2Map' | wc -l)"
echo "  Maps symlink:   $(readlink Maps 2>/dev/null || echo 'not a symlink')"

echo "=== maps this project needs ==="
for want in Flat64 AutomatonLE AbyssalReefLE; do
  hit=$(find maps/ -name "${want}.SC2Map" | head -1)
  printf '  %-16s %s\n' "$want" "${hit:-MISSING}"
done
