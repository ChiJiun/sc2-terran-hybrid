#!/usr/bin/env bash
# Run the project's test suite inside the WSL training environment.
#
# Unlike a Windows run, StarCraft II is importable here, so the requires_sc2
# tests actually execute -- including the fake-versus-real unit interface check
# that the type_name failure showed we needed.
set -u

PREFIX="${SC2_PREFIX:-$HOME/sc2}"
export SC2PATH="$PREFIX/StarCraftII"
export SC2_WSL_DETECT=0

cd "${PROJECT_DIR:-/mnt/c/Users/USER/sc2-terran-hybrid}"

TARGET="${1:-}"
echo "=== full suite ==="
"$PREFIX/venv/bin/python" -m pytest -q -W ignore::DeprecationWarning ${TARGET} 2>&1 | tail -5

echo
echo "=== requires_sc2 tests, verbose (these must RUN, not skip) ==="
"$PREFIX/venv/bin/python" -m pytest -v -W ignore::DeprecationWarning \
  -m requires_sc2 --no-header 2>&1 | grep -E 'PASSED|FAILED|SKIPPED|passed|failed|skipped|no tests ran'
