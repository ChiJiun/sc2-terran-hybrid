"""Tests for the AI Arena packaging rules.

A malformed submission is accepted by the upload form and then simply never
plays, with no useful error. Encoding the rules as tests turns that silent
failure into a local one.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from scripts.package import (
    ENTRY_FILE,
    MAX_ZIP_BYTES,
    build,
    collect_files,
    validate_archive,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def archive(tmp_path) -> Path:
    out = tmp_path / "TerranHybrid.zip"
    report = build(out, root=PROJECT_ROOT)
    assert report.ok, report.summary()
    return out


# --------------------------------------------------------------------------
# file selection
# --------------------------------------------------------------------------


def test_collects_the_entry_file_and_the_bot_package():
    rel = {p.relative_to(PROJECT_ROOT).as_posix() for p in collect_files(PROJECT_ROOT)}
    assert ENTRY_FILE in rel
    assert "ladderbot.json" in rel
    assert any(p.startswith("bot/") for p in rel)


def test_excludes_training_code():
    """``train/`` needs torch, which alone is several times the 50 MB cap."""
    rel = {p.relative_to(PROJECT_ROOT).as_posix() for p in collect_files(PROJECT_ROOT)}
    assert not any(p.startswith("train/") for p in rel)


def test_excludes_tests_notebooks_and_checkpoints():
    rel = {p.relative_to(PROJECT_ROOT).as_posix() for p in collect_files(PROJECT_ROOT)}
    for prefix in ("tests/", "notebooks/", "scripts/", "evaluation/"):
        assert not any(p.startswith(prefix) for p in rel), f"{prefix} must not ship"
    assert not any(p.endswith((".pt", ".ipynb", ".pyc")) for p in rel)


# --------------------------------------------------------------------------
# archive structure -- the rule that is easiest to get wrong
# --------------------------------------------------------------------------


def test_entry_file_is_at_the_archive_root(archive: Path):
    """AI Arena requires the contents zipped, not the directory.

    ``MyBot.zip -> run.py`` is correct; ``MyBot.zip -> MyBot/run.py`` is not, and
    the ladder cannot launch the latter.
    """
    with zipfile.ZipFile(archive) as zf:
        assert ENTRY_FILE in zf.namelist()


def test_nothing_is_nested_under_a_project_directory(archive: Path):
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            assert not name.startswith("sc2-terran-hybrid/")


def test_bot_package_keeps_its_relative_layout(archive: Path):
    """Imports are absolute (``bot.micro.encoder``), so the tree must be intact."""
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
    for expected in (
        "bot/__init__.py",
        "bot/micro/encoder.py",
        "bot/micro/actions.py",
        "bot/macro/build_order.py",
    ):
        assert expected in names


def test_archive_is_well_under_the_size_cap(archive: Path):
    size = archive.stat().st_size
    assert size < MAX_ZIP_BYTES
    assert size < MAX_ZIP_BYTES * 0.1, (
        f"archive is {size / 1024 / 1024:.2f} MB; expected well under 5 MB "
        "without a bundled policy"
    )


def test_archive_contains_no_forbidden_paths(archive: Path):
    assert validate_archive(archive) == []


def test_ladderbot_json_is_valid_and_names_the_entry_file(archive: Path):
    with zipfile.ZipFile(archive) as zf:
        config = json.loads(zf.read("ladderbot.json"))
    bot = next(iter(config["Bots"].values()))
    assert bot["Race"] == "Terran"
    assert bot["Type"] == "Python"
    assert bot["FileName"] == ENTRY_FILE


def test_every_archived_python_file_compiles(archive: Path, tmp_path):
    """Catches a syntax error before it costs a ladder match."""
    import py_compile

    extract = tmp_path / "extracted"
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(extract)
    for path in extract.rglob("*.py"):
        py_compile.compile(str(path), doraise=True)


# --------------------------------------------------------------------------
# validation logic
# --------------------------------------------------------------------------


def test_validate_rejects_an_archive_with_a_nested_root(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("MyBot/run.py", "print('hi')")
        zf.writestr("MyBot/bot/__init__.py", "")
    errors = validate_archive(bad)
    assert any("nested" in e for e in errors)
    assert any(ENTRY_FILE in e for e in errors)


def test_validate_rejects_shipped_training_code(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr(ENTRY_FILE, "print('hi')")
        zf.writestr("train/mappo.py", "import torch")
    assert any("train/" in e for e in validate_archive(bad))


def test_build_reports_a_missing_entry_file(tmp_path):
    """A project with no ``run.py`` must fail loudly, not produce a dud zip."""
    fake_root = tmp_path / "proj"
    (fake_root / "bot").mkdir(parents=True)
    (fake_root / "bot" / "__init__.py").write_text("")
    report = build(tmp_path / "out.zip", root=fake_root)
    assert not report.ok
    assert any(ENTRY_FILE in e for e in report.errors)


def test_build_reports_an_empty_project(tmp_path):
    report = build(tmp_path / "out.zip", root=tmp_path / "empty")
    assert not report.ok
    assert any("no files matched" in e for e in report.errors)


def test_require_model_flag_is_enforced(tmp_path):
    """Guards the second submission: the RL bot without its policy is just the
    scripted bot, and would silently report a misleading Elo."""
    report = build(tmp_path / "out.zip", root=PROJECT_ROOT, require_model=True, dry_run=True)
    if not any(f.endswith(".onnx") for f in report.files):
        assert not report.ok
        assert any("onnx" in e for e in report.errors)


def test_dry_run_writes_nothing(tmp_path):
    out = tmp_path / "should_not_exist.zip"
    report = build(out, root=PROJECT_ROOT, dry_run=True)
    assert report.ok
    assert not out.exists()
    assert report.files


def test_report_summary_mentions_the_size_budget(tmp_path):
    report = build(tmp_path / "out.zip", root=PROJECT_ROOT)
    text = report.summary()
    assert "zip size" in text
    assert "cap" in text


def test_cli_check_mode_succeeds_on_this_project():
    from scripts.package import main

    assert main(["--check"]) == 0
