"""Build and validate the AI Arena submission zip.

The ladder's packaging rules are unforgiving and the failure mode is silent --
an accepted upload that never plays a game, or one that plays with the wrong
brain. This script encodes the rules as assertions so a violation is caught
locally instead of after a ladder match. Rules as checked on 2026-11-17 (sources
in ``docs/reports/eval-pack.md``):

* the entry file is ``run.py`` at the **root** of the archive -- the match
  runner executes ``python run.py`` with ``/bot`` as the working directory, and
  the upload validator looks for ``run.py`` in the zip's top level;
* the archive must be **under 50 MB** (the free-tier cap; supporters get more);
* the bot container is Python **3.12** on Debian bookworm with burnysc2, numpy,
  torch and tensorflow preinstalled -- but **not onnxruntime**. A bot that ships
  a policy without onnxruntime silently falls back to scripted micro on the
  ladder (``bot/micro/rl_policy.try_load`` returns ``None``), so a model in
  the archive without a runtime is an error. ``--wheel`` unpacks a cp312
  manylinux x86_64 wheel into the archive root; ``python run.py`` puts the
  script directory first on ``sys.path``, so it is imported from there without
  touching ``run.py``;
* training code must not be shipped. ``train/`` pulls in torch, and the ladder
  has no use for it.

    python scripts/package.py --check                       # validate, write nothing
    python scripts/package.py --model M.onnx --wheel ORT.whl --smoke
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MAX_ZIP_BYTES = 50 * 1024 * 1024
"""AI Arena's cap on submission size for a free account."""

ENTRY_FILE = "run.py"
"""Must end up at the archive root for the ladder to launch the bot."""

MODEL_ARCNAME = "models/policy.onnx"
"""Where ``bot/micro/rl_policy.DEFAULT_MODEL_PATH`` looks, relative to the root."""

LADDER_PYTHON_TAG = "cp312"
"""The ladder's bot image is ``python:3.12-slim-bookworm``."""

RUNTIME_PACKAGE = "onnxruntime"
"""Needed by RL micro and absent from the ladder image."""

# Everything the bot needs at match time and nothing else.
INCLUDE = (
    ENTRY_FILE,
    "ladderbot.json",
    "bot/**/*.py",
    "models/*.onnx",
)

# Belt and braces on top of INCLUDE: anything matching these is refused even if
# a future glob accidentally selects it.
FORBIDDEN = (
    "train/*",
    "tests/*",
    "notebooks/*",
    "evaluation/*",
    "scripts/*",
    "*.pt",
    "*.ckpt",
    "*.pyc",
    "*.ipynb",
    ".git/*",
    "**/__pycache__/*",
)


@dataclass
class PackageReport:
    files: list[str] = field(default_factory=list)
    total_bytes: int = 0
    zip_bytes: int = 0
    vendored: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        lines = [
            f"files:      {len(self.files)}",
            f"uncompressed: {self.total_bytes / 1024:.1f} KiB",
            f"zip size:     {self.zip_bytes / 1024:.1f} KiB "
            f"({self.zip_bytes / MAX_ZIP_BYTES * 100:.2f}% of the 50 MB cap)",
        ]
        if self.vendored:
            lines.append(f"vendored:     {', '.join(self.vendored)}")
        lines += [f"ERROR: {e}" for e in self.errors]
        return "\n".join(lines)


def collect_files(root: Path = PROJECT_ROOT) -> list[Path]:
    """Resolve ``INCLUDE`` against ``root``, skipping forbidden paths."""
    found: list[Path] = []
    for pattern in INCLUDE:
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if _is_forbidden(rel):
                continue
            if path not in found:
                found.append(path)
    return found


def _is_forbidden(rel_path: str) -> bool:
    return any(
        fnmatch.fnmatch(rel_path, pat) or fnmatch.fnmatch(rel_path, pat.replace("**/", "*/"))
        or rel_path.startswith(pat.rstrip("*"))
        for pat in FORBIDDEN
    )


# ----------------------------------------------------------------------
# vendored wheels
# ----------------------------------------------------------------------

_WHEEL_RE = re.compile(
    r"^(?P<name>[^-]+)-(?P<version>[^-]+)(-\d[^-]*)?-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl$"
)


def wheel_problems(wheel: Path) -> list[str]:
    """Why a wheel cannot run in the ladder's bot container, if it cannot."""
    m = _WHEEL_RE.match(wheel.name)
    if not m:
        return [f"{wheel.name}: not a wheel file name"]
    problems = []
    pys = m["py"].split(".")
    abis = m["abi"].split(".")
    plats = m["plat"].split(".")
    pure = "none" in abis and "any" in plats
    if not pure:
        if LADDER_PYTHON_TAG not in pys and "abi3" not in abis:
            problems.append(
                f"{wheel.name}: built for {m['py']}, the ladder runs Python 3.12 ({LADDER_PYTHON_TAG})"
            )
        if not any(p.startswith(("manylinux", "linux")) and p.endswith("x86_64") for p in plats):
            problems.append(f"{wheel.name}: platform {m['plat']} is not Linux x86_64")
    return problems


def wheel_members(wheel: Path) -> list[tuple[str, zipfile.ZipInfo]]:
    """``(arcname, info)`` for every file a wheel installs into site-packages."""
    out = []
    with zipfile.ZipFile(wheel) as zf:
        for info in zf.infolist():
            name = info.filename
            # ``*.data/`` holds scripts and headers installed outside
            # site-packages; nothing a bot imports.
            if info.is_dir() or name.split("/", 1)[0].endswith(".data"):
                continue
            if name.endswith(".pyc") or "/__pycache__/" in f"/{name}":
                continue
            out.append((name, info))
    return out


# ----------------------------------------------------------------------
# building
# ----------------------------------------------------------------------


def build(
    output: Path,
    *,
    root: Path = PROJECT_ROOT,
    require_model: bool = False,
    dry_run: bool = False,
    model: Optional[Path] = None,
    no_model: bool = False,
    wheels: tuple = (),
    allow_missing_runtime: bool = False,
) -> PackageReport:
    """Assemble the submission zip and validate it.

    ``require_model`` is off by default so the scripted-only bot can be packaged
    and submitted before any policy exists -- that first upload establishes a
    baseline Elo, which the RL version is later measured against.

    ``model`` ships that ONNX file as ``models/policy.onnx`` instead of the
    checkout's copy (which a training run may be rewriting); ``no_model`` ships
    none. ``wheels`` are unpacked into the archive root.
    """
    report = PackageReport()
    files = collect_files(root)

    if not files:
        report.errors.append("no files matched the include patterns")
        return report

    # (source path, arcname) pairs
    entries = [(p, p.relative_to(root).as_posix()) for p in files]
    entries = [(p, rel) for p, rel in entries if not rel.startswith("models/")]
    if model is not None and no_model:
        report.errors.append("--model and --no-model are mutually exclusive")
    if model is not None:
        model = Path(model)
        if not model.is_file():
            report.errors.append(f"model {model} does not exist")
        else:
            entries.append((model, MODEL_ARCNAME))
    elif not no_model:
        entries += [(p, p.relative_to(root).as_posix()) for p in files
                    if p.relative_to(root).as_posix().startswith("models/")]

    rel_paths = [rel for _, rel in entries]

    if ENTRY_FILE not in rel_paths:
        report.errors.append(
            f"entry file {ENTRY_FILE!r} is missing; the ladder would have nothing to launch"
        )

    models = [p for p in rel_paths if p.endswith(".onnx")]
    if require_model and not models:
        report.errors.append("no .onnx policy found but require_model was set")

    wheel_entries: list[tuple[Path, str, zipfile.ZipInfo]] = []
    for wheel in wheels:
        wheel = Path(wheel)
        if not wheel.is_file():
            report.errors.append(f"wheel {wheel} does not exist")
            continue
        report.errors += wheel_problems(wheel)
        report.vendored.append(wheel.name)
        for arcname, info in wheel_members(wheel):
            if arcname in rel_paths:
                report.errors.append(f"{wheel.name} would overwrite {arcname}")
                continue
            wheel_entries.append((wheel, arcname, info))

    vendored_tops = {a.split("/")[0] for _, a, _ in wheel_entries}
    if models and RUNTIME_PACKAGE not in vendored_tops and not allow_missing_runtime:
        report.errors.append(
            "a policy is bundled but onnxruntime is not: the ladder image has no onnxruntime, "
            "so the bot would silently play scripted micro. Pass --wheel <onnxruntime cp312 "
            "manylinux x86_64 wheel>, or --no-model for a scripted-only bot"
        )

    report.files = rel_paths + [a for _, a, _ in wheel_entries]
    report.total_bytes = sum(p.stat().st_size for p, _ in entries if p.is_file()) + sum(
        i.file_size for _, _, i in wheel_entries
    )

    if dry_run:
        # Estimate rather than write. Compression only shrinks things, so an
        # uncompressed estimate that fits guarantees the real archive fits too.
        report.zip_bytes = report.total_bytes
    elif report.ok:
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path, rel in entries:
                zf.write(path, arcname=rel)
            open_wheels: dict = {}
            try:
                for wheel, arcname, info in wheel_entries:
                    src = open_wheels.setdefault(wheel, zipfile.ZipFile(wheel))
                    out_info = zipfile.ZipInfo(arcname, date_time=info.date_time)
                    out_info.external_attr = info.external_attr
                    out_info.compress_type = zipfile.ZIP_DEFLATED
                    zf.writestr(out_info, src.read(info))
            finally:
                for z in open_wheels.values():
                    z.close()
        report.zip_bytes = output.stat().st_size

    if report.zip_bytes > MAX_ZIP_BYTES:
        report.errors.append(
            f"archive is {report.zip_bytes / 1024 / 1024:.1f} MB, over the 50 MB cap"
        )
    return report


def validate_archive(path: Path, *, allow_missing_runtime: bool = False) -> list[str]:
    """Re-open a built zip and check it against the ladder's rules.

    Deliberately independent of ``build`` -- it inspects the artifact that will
    actually be uploaded, so a bug in the builder cannot mask itself.
    """
    errors: list[str] = []
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()

        if ENTRY_FILE not in names:
            errors.append(f"{ENTRY_FILE} is not at the archive root")

        # The classic mistake: zipping the project directory itself, so every
        # path gains a prefix and the ladder cannot find the entry point.
        roots = {n.split("/")[0] for n in names if "/" in n}
        if len(names) > 1 and ENTRY_FILE not in names and len(roots) == 1:
            errors.append(f"everything is nested under {roots.pop()!r}; zip the contents instead")

        for name in names:
            if _is_forbidden(name):
                errors.append(f"forbidden path in archive: {name}")

        has_model = any(n.endswith(".onnx") for n in names)
        has_runtime = any(n.startswith(f"{RUNTIME_PACKAGE}/") for n in names)
        if has_model and not has_runtime and not allow_missing_runtime:
            errors.append(
                "archive bundles a policy but not onnxruntime; on the ladder the bot "
                "would fall back to scripted micro"
            )
        for name in names:
            m = re.search(r"\.cpython-(\d+)-", name)
            if m and m.group(1) != LADDER_PYTHON_TAG[2:]:
                errors.append(f"{name} is a CPython {m.group(1)} extension; the ladder runs 3.12")
                break

        if path.stat().st_size > MAX_ZIP_BYTES:
            errors.append("archive exceeds the 50 MB cap")
    return errors


# ----------------------------------------------------------------------
# smoke test from a clean directory
# ----------------------------------------------------------------------

SMOKE_CODE = r"""
import json, os, sys
root = os.getcwd()
sys.path.insert(0, root)  # what `python run.py` does for the script directory
import numpy as np
report = {"python": sys.version.split()[0], "numpy": np.__version__}
try:
    import onnxruntime
    report["onnxruntime"] = onnxruntime.__version__
    report["onnxruntime_from_zip"] = os.path.abspath(onnxruntime.__file__).startswith(root)
except ImportError as exc:
    report["onnxruntime"] = None
    report["onnxruntime_error"] = str(exc)
import sc2
report["burnysc2_path"] = os.path.dirname(sc2.__file__)
try:
    from importlib.metadata import version
    report["burnysc2"] = version("burnysc2")
except Exception:
    report["burnysc2"] = None
import run  # the entry module imports cleanly
# The ladder path, with only the network call replaced: the match runner's own
# command line has to parse, and the library function run.py calls has to exist.
import sc2.main as sc2_main
assert callable(sc2_main.play_from_websocket)
ladder = {}
async def fake_play(ws, player, realtime, portconfig, **kwargs):
    ladder.update(url=ws, server=portconfig.server, players=portconfig.players,
                  opponent=player.ai.opponent_id)
sc2_main.play_from_websocket = fake_play
run.main(["--GamePort", "5677", "--StartPort", "5690",
          "--LadderServer", "127.0.0.1", "--OpponentId", "smoke"])
report["ladder_entry_ok"] = ladder == {
    "url": "ws://127.0.0.1:5677/sc2api", "server": [5692, 5693],
    "players": [[5694, 5695]], "opponent": "smoke",
}
from bot.hybrid_bot import TerranHybridBot
TerranHybridBot()
from bot.micro.encoder import OBS_DIM
from bot.micro.actions import ACTION_DIM
from bot.micro.rl_policy import DEFAULT_MODEL_PATH, try_load
report["model_path"] = str(DEFAULT_MODEL_PATH)
report["model_present"] = DEFAULT_MODEL_PATH.exists()
policy = try_load()
report["policy_loaded"] = policy is not None
if policy is not None:
    obs = np.zeros((4, OBS_DIM), dtype=np.float32)
    acts = policy.act(obs, np.ones((4, ACTION_DIM), dtype=bool))
    report["inference_ok"] = acts.shape == (4,) and all(0 <= a < ACTION_DIM for a in acts)
print("SMOKE " + json.dumps(report))
"""


def smoke_test(archive: Path, python: str = sys.executable, *, keep: Optional[Path] = None) -> dict:
    """Unpack the archive into an empty directory and import the bot from it.

    Runs ``python -I`` so neither the checkout, ``PYTHONPATH`` nor user
    site-packages can leak in: the bot must load from the archive alone plus
    whatever the interpreter itself has installed (pass the ladder-like
    interpreter as ``python`` to emulate the ladder image).
    """
    tmp = tempfile.mkdtemp(prefix="aiarena_smoke_") if keep is None else str(keep)
    dest = Path(tmp)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError(f"smoke directory {dest} is not empty")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest)
    proc = subprocess.run(
        [python, "-I", "-c", SMOKE_CODE], cwd=dest, capture_output=True, text=True, timeout=300
    )
    result: dict = {"dir": str(dest), "returncode": proc.returncode}
    for line in proc.stdout.splitlines():
        if line.startswith("SMOKE "):
            result.update(json.loads(line[len("SMOKE "):]))
    if proc.returncode != 0:
        result["stderr"] = proc.stderr[-4000:]
    return result


def smoke_problems(result: dict, *, expect_policy: bool) -> list[str]:
    problems = []
    if result.get("returncode") != 0:
        problems.append(f"smoke import failed:\n{result.get('stderr', '')}")
        return problems
    if expect_policy:
        if not result.get("policy_loaded"):
            problems.append(
                f"policy did not load from the archive (onnxruntime: {result.get('onnxruntime')}, "
                f"{result.get('onnxruntime_error', '')})"
            )
        elif not result.get("inference_ok"):
            problems.append("policy loaded but inference returned invalid actions")
    if not result.get("ladder_entry_ok"):
        problems.append("run.py did not reach the ladder join with the match runner's arguments")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package the bot for AI Arena.")
    parser.add_argument("-o", "--output", default="dist/TerranHybrid.zip")
    parser.add_argument(
        "--check", action="store_true", help="validate without writing the archive"
    )
    parser.add_argument(
        "--require-model", action="store_true", help="fail if no .onnx policy is bundled"
    )
    parser.add_argument("--model", default=None,
                        help="ship this ONNX file as models/policy.onnx instead of the checkout's")
    parser.add_argument("--no-model", action="store_true",
                        help="ship no policy (scripted-only bot; no onnxruntime needed)")
    parser.add_argument("--wheel", action="append", default=[], metavar="WHEEL",
                        help="unpack a cp312 manylinux x86_64 wheel into the archive root "
                             "(repeatable); needed for onnxruntime")
    parser.add_argument("--allow-missing-runtime", action="store_true",
                        help="bundle a policy without onnxruntime anyway")
    parser.add_argument("--smoke", action="store_true",
                        help="after building, unpack into a clean directory and load the bot")
    parser.add_argument("--smoke-python", default=sys.executable,
                        help="interpreter for --smoke; use one that mirrors the ladder image")
    args = parser.parse_args(argv)

    output = Path(args.output)
    report = build(
        output,
        require_model=args.require_model,
        dry_run=args.check,
        model=Path(os.path.expanduser(args.model)) if args.model else None,
        no_model=args.no_model,
        wheels=tuple(Path(os.path.expanduser(w)) for w in args.wheel),
        allow_missing_runtime=args.allow_missing_runtime,
    )
    print(report.summary())

    if report.ok and not args.check:
        for err in validate_archive(output, allow_missing_runtime=args.allow_missing_runtime):
            report.errors.append(err)
            print(f"ERROR: {err}")

    if report.ok and args.smoke and not args.check:
        result = smoke_test(output, args.smoke_python)
        print("smoke:", json.dumps({k: v for k, v in result.items() if k != "stderr"}, indent=2))
        expect = any(f.endswith(".onnx") for f in report.files) and not args.allow_missing_runtime
        for err in smoke_problems(result, expect_policy=expect):
            report.errors.append(err)
            print(f"ERROR: {err}")

    if not report.ok:
        return 1
    print("\nOK" + ("" if args.check else f" -> {output}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
