"""Build and validate the AI Arena submission zip.

The ladder's packaging rules are unforgiving and the failure mode is silent --
an accepted upload that never plays a game. This script encodes the rules as
assertions so a violation is caught locally instead of after a rejected match:

* the entry file must sit at the **root** of the archive, not inside a folder
  (AI Arena documents this explicitly: zip the *contents*, not the directory);
* the whole archive must be **under 50 MB**;
* training code must not be shipped. ``train/`` pulls in torch, which alone
  exceeds the size cap, and the ladder has no use for it.

Run ``python scripts/package.py --check`` to validate without writing anything.
"""

from __future__ import annotations

import argparse
import fnmatch
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MAX_ZIP_BYTES = 50 * 1024 * 1024
"""AI Arena's hard cap on submission size."""

ENTRY_FILE = "run.py"
"""Must end up at the archive root for the ladder to launch the bot."""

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


def build(
    output: Path,
    *,
    root: Path = PROJECT_ROOT,
    require_model: bool = False,
    dry_run: bool = False,
) -> PackageReport:
    """Assemble the submission zip and validate it.

    ``require_model`` is off by default so the scripted-only bot can be packaged
    and submitted before any policy exists -- that first upload establishes a
    baseline Elo, which the RL version is later measured against.
    """
    report = PackageReport()
    files = collect_files(root)

    if not files:
        report.errors.append("no files matched the include patterns")
        return report

    rel_paths = [p.relative_to(root).as_posix() for p in files]

    if ENTRY_FILE not in rel_paths:
        report.errors.append(
            f"entry file {ENTRY_FILE!r} is missing; the ladder would have nothing to launch"
        )

    models = [p for p in rel_paths if p.endswith(".onnx")]
    if require_model and not models:
        report.errors.append("no .onnx policy found but require_model was set")

    report.files = rel_paths
    report.total_bytes = sum(p.stat().st_size for p in files)

    if dry_run:
        # Estimate rather than write. Compression only shrinks things, so an
        # uncompressed estimate that fits guarantees the real archive fits too.
        report.zip_bytes = report.total_bytes
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path, rel in zip(files, rel_paths):
                zf.write(path, arcname=rel)
        report.zip_bytes = output.stat().st_size

    if report.zip_bytes > MAX_ZIP_BYTES:
        report.errors.append(
            f"archive is {report.zip_bytes / 1024 / 1024:.1f} MB, over the 50 MB cap"
        )
    return report


def validate_archive(path: Path) -> list[str]:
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

        if path.stat().st_size > MAX_ZIP_BYTES:
            errors.append("archive exceeds the 50 MB cap")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package the bot for AI Arena.")
    parser.add_argument("-o", "--output", default="dist/TerranHybrid.zip")
    parser.add_argument(
        "--check", action="store_true", help="validate without writing the archive"
    )
    parser.add_argument(
        "--require-model", action="store_true", help="fail if no .onnx policy is bundled"
    )
    args = parser.parse_args(argv)

    output = Path(args.output)
    report = build(
        output, require_model=args.require_model, dry_run=args.check
    )
    print(report.summary())

    if report.ok and not args.check:
        for err in validate_archive(output):
            report.errors.append(err)
            print(f"ERROR: {err}")

    if not report.ok:
        return 1
    print("\nOK" + ("" if args.check else f" -> {output}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
