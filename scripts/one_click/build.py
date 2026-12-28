"""Build dist/sc2-terran-ai.zip: the bot plus a one-click launcher for a friend's PC.

Takes the committed files, so commit first. Usage: python scripts/one_click/build.py
"""

import io
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "dist" / "sc2-terran-ai.zip"
BOT = ["run.py", "bot", "models/policy.onnx", "models/winrate.onnx", "models/winrate.npz"]
LAUNCHER = ["play.bat", "play.ps1", "play.sh", "requirements-play.txt", "README.md"]


def main() -> None:
    archive = subprocess.run(
        ["git", "archive", "--format=zip", "HEAD", *BOT, *(f"scripts/one_click/{n}" for n in LAUNCHER)],
        cwd=ROOT, check=True, capture_output=True,
    ).stdout
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as source, \
            zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as target:
        for name in source.namelist():
            if not name.endswith("/"):
                entry = zipfile.ZipInfo("sc2-terran-ai/" + name.removeprefix("scripts/one_click/"), (2026, 1, 1, 0, 0, 0))
                entry.compress_type = zipfile.ZIP_DEFLATED
                entry.create_system = 3  # Unix, or macOS and Linux ignore the mode below
                entry.external_attr = (0o755 if name.endswith(".sh") else 0o644) << 16
                target.writestr(entry, source.read(name))
    with zipfile.ZipFile(OUT) as built:
        assert built.testzip() is None
        print(f"{OUT} ({OUT.stat().st_size:,} bytes, {len(built.namelist())} files)")


if __name__ == "__main__":
    main()
