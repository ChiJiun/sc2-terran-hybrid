#!/usr/bin/env bash
# Set up headless StarCraft II and the training environment inside WSL.
#
# Needs no sudo. Two things would normally require it and both are avoided:
#   * unzip           -> Python's zipfile module handles the password-protected
#                        Blizzard archives, so no apt install is needed.
#   * pip             -> `python3 -m venv` bootstraps its own pip via ensurepip.
#
# LICENCE
# -------
# The Blizzard archives are password-protected with 'iagreetotheeula', and
# entering that password constitutes agreement to Blizzard's AI and Machine
# Learning License:
#
#     http://blzdistsc2-a.akamaihd.net/AI_AND_MACHINE_LEARNING_LICENSE.html
#
# That is a legal agreement binding whoever runs this script, so it is not
# accepted by default. Pass --accept-blizzard-aiml-license to make the
# acceptance an explicit, deliberate act.
#
# Usage:
#   bash setup_wsl.sh --accept-blizzard-aiml-license
#   bash setup_wsl.sh --accept-blizzard-aiml-license --skip-maps

set -euo pipefail

SC2_VERSION="4.10"
SC2_URL="http://blzdistsc2-a.akamaihd.net/Linux/SC2.4.10.zip"
MAP_PACKS=("Melee" "Ladder2019Season3")
ZIP_PASSWORD="iagreetotheeula"

# Installed on the WSL filesystem, not /mnt/c. Reading thousands of small game
# files across the Windows filesystem boundary is dramatically slower, and this
# is the hot path for every episode reset.
PREFIX="${SC2_PREFIX:-$HOME/sc2}"
SC2_DIR="$PREFIX/StarCraftII"
VENV="$PREFIX/venv"
CACHE="$PREFIX/downloads"
PROJECT="${PROJECT_DIR:-/mnt/c/Users/USER/sc2-terran-hybrid}"

ACCEPTED=0
SKIP_MAPS=0
for arg in "$@"; do
  case "$arg" in
    --accept-blizzard-aiml-license) ACCEPTED=1 ;;
    --skip-maps) SKIP_MAPS=1 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

log() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

# Extract a password-protected Blizzard archive into $2.
#
# Prefers unzip, which decrypts in C. Python's zipfile falls back to a
# pure-Python ZipCrypto implementation that runs at roughly 100 MiB/min on this
# hardware -- about 40 minutes for the 3.9 GB game archive versus well under a
# minute for unzip. The Python path exists only so the script needs no sudo;
# if you have root, installing unzip first is a much better trade.
extract() {
  local zip="$1" dest="$2"
  mkdir -p "$dest"
  if command -v unzip >/dev/null 2>&1; then
    unzip -q -o -P "$ZIP_PASSWORD" "$zip" -d "$dest"
  else
    local mib
    mib=$(( $(stat -c %s "$zip") / 1024 / 1024 ))
    echo "  unzip not installed; falling back to Python zipfile."
    echo "  ZipCrypto decryption is pure-Python and slow: ~${mib} MiB at"
    echo "  roughly 100 MiB/min, so expect about $(( mib / 100 )) minutes."
    echo "  To make this fast instead: sudo apt install unzip, then re-run."
    ZIP="$zip" DEST="$dest" PW="$ZIP_PASSWORD" "$VENV/bin/python" - <<'PY'
import os, sys, time, zipfile
from pathlib import Path

zip_path = Path(os.environ["ZIP"])
dest = Path(os.environ["DEST"])
pw = os.environ["PW"].encode()

with zipfile.ZipFile(zip_path) as zf:
    members = [i for i in zf.infolist() if not i.is_dir()]
    total = sum(i.file_size for i in members) or 1
    done = 0
    started = time.monotonic()
    for i, info in enumerate(members):
        zf.extract(info, dest, pwd=pw)
        done += info.file_size
        # Progress matters here: a silent 40-minute extraction is
        # indistinguishable from a hang, which is exactly what happened the
        # first time this ran.
        if i % 200 == 0 or done == total:
            pct = done / total * 100
            elapsed = time.monotonic() - started
            rate = done / 1024**2 / max(elapsed, 1e-6)
            eta = (total - done) / 1024**2 / max(rate, 1e-6) / 60
            sys.stdout.write(
                f"\r    {pct:5.1f}%  {done/1024**3:5.2f}/{total/1024**3:.2f} GiB  "
                f"{rate:5.1f} MiB/s  ETA {eta:4.1f} min"
            )
            sys.stdout.flush()
    print()
PY
  fi
}

if [ "$ACCEPTED" -ne 1 ]; then
  cat >&2 <<'EOF'
Refusing to proceed: Blizzard's AI and Machine Learning License has not been
accepted.

Extracting the StarCraft II archives requires the password 'iagreetotheeula',
and using it means agreeing to:

    http://blzdistsc2-a.akamaihd.net/AI_AND_MACHINE_LEARNING_LICENSE.html

Read it, and if you agree, re-run with:

    bash setup_wsl.sh --accept-blizzard-aiml-license
EOF
  exit 1
fi

mkdir -p "$PREFIX" "$CACHE"

# ---------------------------------------------------------------------------
log "Checking the environment"
# ---------------------------------------------------------------------------
python3 --version
echo "cores: $(nproc)   free disk: $(df -h "$PREFIX" | awk 'NR==2 {print $4}')"

if [ ! -d "$PROJECT" ]; then
  echo "project not found at $PROJECT" >&2
  echo "set PROJECT_DIR to its location and re-run" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
log "Creating the virtualenv"
# ---------------------------------------------------------------------------
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" --version

# ---------------------------------------------------------------------------
log "Installing Python dependencies"
# ---------------------------------------------------------------------------
# CPU-only torch on purpose. Measured on this hardware, the whole training run
# spends about ten minutes inside the network and the rest inside the StarCraft II
# simulation, which is CPU-bound -- so the CUDA build would buy nothing while
# costing roughly 2 GB of extra download.
"$VENV/bin/python" -m pip install --quiet \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  torch
"$VENV/bin/python" -m pip install --quiet \
  burnysc2 numpy onnx onnxruntime pytest

"$VENV/bin/python" - <<'PY'
import importlib
for mod in ("torch", "sc2", "numpy", "onnxruntime"):
    m = importlib.import_module(mod)
    print(f"  {mod:<12} {getattr(m, '__version__', 'n/a')}")
PY

# ---------------------------------------------------------------------------
log "Downloading StarCraft II $SC2_VERSION (headless Linux build, ~3.5 GB)"
# ---------------------------------------------------------------------------
SC2_ZIP="$CACHE/SC2.$SC2_VERSION.zip"
if [ -d "$SC2_DIR/Versions" ]; then
  echo "already installed at $SC2_DIR, skipping"
else
  # -c resumes a partial download, which matters for a file this size.
  wget -c -O "$SC2_ZIP" "$SC2_URL"

  log "Extracting"
  extract "$SC2_ZIP" "$PREFIX"
fi

# The game binary ships without the execute bit after a zipfile extraction,
# because ZipCrypto archives written on Windows carry no POSIX permissions.
find "$SC2_DIR/Versions" -name 'SC2_x64' -exec chmod +x {} \; 2>/dev/null || true

# ---------------------------------------------------------------------------
if [ "$SKIP_MAPS" -eq 0 ]; then
log "Downloading map packs"
# ---------------------------------------------------------------------------
mkdir -p "$SC2_DIR/Maps"
for pack in "${MAP_PACKS[@]}"; do
  zip="$CACHE/$pack.zip"
  [ -f "$zip" ] || wget -c -q --show-progress -O "$zip" \
    "http://blzdistsc2-a.akamaihd.net/MapPacks/$pack.zip"
  echo "  $pack:"
  extract "$zip" "$SC2_DIR/Maps"
done
fi

# ---------------------------------------------------------------------------
log "Verifying"
# ---------------------------------------------------------------------------
BINARY=$(find "$SC2_DIR/Versions" -name 'SC2_x64' | head -1)
echo "  binary:  ${BINARY:-NOT FOUND}"
echo "  version: $(basename "$(dirname "${BINARY:-/none}")")"
MAP_COUNT=$(find "$SC2_DIR/Maps" -name '*.SC2Map' 2>/dev/null | wc -l)
echo "  maps:    $MAP_COUNT"
[ -n "${BINARY:-}" ] && [ -x "$BINARY" ] || { echo "binary missing or not executable" >&2; exit 1; }
[ "$MAP_COUNT" -gt 0 ] || { echo "no maps found" >&2; exit 1; }

# ---------------------------------------------------------------------------
log "Running the project's offline test suite"
# ---------------------------------------------------------------------------
# Confirms the code works under this Python and numpy before StarCraft II is
# involved at all, so a later failure can be attributed to the game setup rather
# than to the code.
cd "$PROJECT"
SC2PATH="$SC2_DIR" "$VENV/bin/python" -m pytest -q -W ignore::DeprecationWarning \
  || echo "  NOTE: some tests failed under Python $("$VENV/bin/python" -c 'import sys;print(".".join(map(str,sys.version_info[:2])))')"

cat <<EOF

$(printf '\033[1m==> Done\033[0m')

  SC2PATH   $SC2_DIR
  venv      $VENV
  project   $PROJECT

Next, a smoke test -- one full game against the built-in AI:

  cd $PROJECT
  SC2PATH=$SC2_DIR $VENV/bin/python run.py --local \\
      --map AutomatonLE --difficulty VeryEasy --race Zerg --micro scripted

Then training:

  SC2PATH=$SC2_DIR $VENV/bin/python -m train.train_micro \\
      --steps 100000 --checkpoint-dir $PREFIX/checkpoints --map Flat64
EOF
