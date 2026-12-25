"""Build dist/sc2-ai-friend.zip: the bot plus a one-click launcher for a friend's PC.

Takes the committed files, so commit first. Usage: python scripts/friend/build.py
"""

import io
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "dist" / "sc2-ai-friend.zip"
BOT = ["run.py", "bot", "models/policy.onnx"]
LAUNCHER = ["play.bat", "play.ps1", "requirements-friend.txt"]


def main() -> None:
    archive = subprocess.run(
        ["git", "archive", "--format=zip", "HEAD", *BOT, *(f"scripts/friend/{n}" for n in LAUNCHER)],
        cwd=ROOT, check=True, capture_output=True,
    ).stdout
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as source, \
            zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as target:
        for name in source.namelist():
            if not name.endswith("/"):
                target.writestr("sc2-ai/" + name.removeprefix("scripts/friend/"), source.read(name))
    with zipfile.ZipFile(OUT) as built:
        assert built.testzip() is None
        print(f"{OUT} ({OUT.stat().st_size:,} bytes, {len(built.namelist())} files)")


if __name__ == "__main__":
    main()
