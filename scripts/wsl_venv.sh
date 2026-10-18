#!/usr/bin/env bash
# Create the training virtualenv and install dependencies.
#
# Split out from setup_wsl.sh so it can run before any licence decision: nothing
# here touches Blizzard's archives. Fully reversible with `rm -rf ~/sc2/venv`.
#
# Ubuntu 26.04 ships python3.14 without ensurepip (that lives in the separate
# python3.14-venv package, which needs sudo). So the venv is created with
# --without-pip -- which does not need ensurepip -- and pip is then bootstrapped
# from PyPA's official get-pip.py. Same end state, no root required.
set -euo pipefail

PREFIX="${SC2_PREFIX:-$HOME/sc2}"
VENV="$PREFIX/venv"
CACHE="$PREFIX/downloads"

mkdir -p "$PREFIX" "$CACHE"

if [ ! -x "$VENV/bin/python" ]; then
  echo "--- creating venv (without pip) ---"
  python3 -m venv --without-pip "$VENV"
fi

if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  echo "--- bootstrapping pip from get-pip.py ---"
  [ -f "$CACHE/get-pip.py" ] || wget -q -O "$CACHE/get-pip.py" https://bootstrap.pypa.io/get-pip.py
  "$VENV/bin/python" "$CACHE/get-pip.py" --quiet
fi

echo "venv python: $("$VENV/bin/python" --version)"
echo "pip:         $("$VENV/bin/python" -m pip --version)"

echo "--- CPU-only torch ---"
# CPU build on purpose: the training run spends roughly ten minutes inside the
# network and the rest inside the CPU-bound StarCraft II simulation, so the CUDA
# build would add about 2 GB of download for no benefit.
"$VENV/bin/python" -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  torch 2>&1 | tail -3

echo "--- burnysc2, numpy, onnx, onnxruntime, pytest ---"
"$VENV/bin/python" -m pip install \
  burnysc2 numpy onnx onnxruntime pytest 2>&1 | tail -3

echo "--- installed versions ---"
"$VENV/bin/python" - <<'PY'
import importlib
for name in ("torch", "sc2", "numpy", "onnx", "onnxruntime", "pytest"):
    try:
        mod = importlib.import_module(name)
        print(f"  {name:<12} {getattr(mod, '__version__', 'n/a')}")
    except Exception as exc:
        print(f"  {name:<12} FAILED: {type(exc).__name__}: {exc}")
PY

echo "--- disk used by venv ---"
du -sh "$VENV"
