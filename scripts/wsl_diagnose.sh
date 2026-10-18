#!/usr/bin/env bash
# Is the setup still running, and is the extraction actually complete?
# A 3.9 GB archive that yielded 1.1 GB on disk is the signature of an extraction
# that was interrupted, so compare the archive's own manifest against the files
# that landed.
set -u

PREFIX="${SC2_PREFIX:-$HOME/sc2}"
SC2="$PREFIX/StarCraftII"
CACHE="$PREFIX/downloads"
VENV="$PREFIX/venv"

echo "=== still-running processes ==="
pgrep -af 'setup_wsl|SC2_x64|wget|zipfile' | sed 's/^/  /' || echo "  none"

echo "=== archive integrity and manifest vs disk ==="
SC2_ZIP="$CACHE/SC2.4.10.zip" SC2_DIR="$SC2" "$VENV/bin/python" - <<'PY'
import os, zipfile
from pathlib import Path

src = Path(os.environ["SC2_ZIP"])
dest = Path(os.environ["SC2_DIR"]).parent

print(f"  archive: {src.stat().st_size / 1024**3:.2f} GiB")
try:
    with zipfile.ZipFile(src) as zf:
        bad = zf.testzip()
        names = [n for n in zf.namelist() if not n.endswith("/")]
        total = sum(i.file_size for i in zf.infolist())
        print(f"  central directory: {len(names)} files, {total / 1024**3:.2f} GiB uncompressed")
        print(f"  corrupt member: {bad or 'none'}")

        missing = [n for n in names if not (dest / n).exists()]
        print(f"  missing on disk: {len(missing)}")
        for n in missing[:8]:
            print(f"    {n}")
        if len(missing) > 8:
            print(f"    ... and {len(missing) - 8} more")
except Exception as exc:
    print(f"  FAILED to read archive: {type(exc).__name__}: {exc}")
PY

echo "=== on-disk size ==="
du -sh "$SC2" 2>/dev/null | sed 's/^/  /'
