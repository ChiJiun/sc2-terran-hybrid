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
    report = build(out, root=PROJECT_ROOT, no_model=True)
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
    report = build(out, root=PROJECT_ROOT, dry_run=True, no_model=True)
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

    assert main(["--check", "--no-model"]) == 0


# --------------------------------------------------------------------------
# ladder runtime: Python 3.12, no onnxruntime preinstalled
# --------------------------------------------------------------------------


def fake_wheel(path: Path, files: dict) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return path


ORT_WHEEL = "onnxruntime-1.28.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"


@pytest.fixture()
def ort_wheel(tmp_path) -> Path:
    return fake_wheel(tmp_path / ORT_WHEEL, {
        "onnxruntime/__init__.py": "__version__ = 'fake'\n",
        "onnxruntime/capi/_pybind_state.cpython-312-x86_64-linux-gnu.so": b"\x7fELF",
        "onnxruntime-1.28.0.dist-info/METADATA": "Name: onnxruntime\n",
        "onnxruntime-1.28.0.data/scripts/onnxruntime_test": "#!/bin/sh\n",
        "onnxruntime/__pycache__/x.cpython-312.pyc": b"",
    })


@pytest.fixture()
def model_file(tmp_path) -> Path:
    p = tmp_path / "chosen.onnx"
    p.write_bytes(b"onnx bytes")
    return p


def test_a_policy_without_onnxruntime_is_refused(tmp_path, model_file):
    """The ladder image has no onnxruntime: the bot would silently play scripted."""
    report = build(tmp_path / "out.zip", root=PROJECT_ROOT, model=model_file)
    assert not report.ok
    assert any("onnxruntime" in e for e in report.errors)
    assert not (tmp_path / "out.zip").exists()


def test_check_mode_also_refuses_a_policy_without_runtime(model_file):
    from scripts.package import main

    assert main(["--check", "--model", str(model_file)]) == 1


def test_scripted_only_zip_needs_no_runtime(tmp_path):
    report = build(tmp_path / "out.zip", root=PROJECT_ROOT, no_model=True)
    assert report.ok, report.summary()
    assert not any(f.endswith(".onnx") for f in report.files)


def test_model_option_ships_the_chosen_file_as_the_default_path(tmp_path, model_file, ort_wheel):
    out = tmp_path / "out.zip"
    report = build(out, root=PROJECT_ROOT, model=model_file, wheels=(ort_wheel,))
    assert report.ok, report.summary()
    with zipfile.ZipFile(out) as zf:
        assert zf.read("models/policy.onnx") == b"onnx bytes"
        assert [n for n in zf.namelist() if n.endswith(".onnx")] == ["models/policy.onnx"]


def test_wheel_is_unpacked_at_the_root_without_data_or_bytecode(tmp_path, model_file, ort_wheel):
    """``python run.py`` puts the zip root on sys.path, so this is importable."""
    out = tmp_path / "out.zip"
    report = build(out, root=PROJECT_ROOT, model=model_file, wheels=(ort_wheel,))
    assert report.ok, report.summary()
    assert report.vendored == [ORT_WHEEL]
    with zipfile.ZipFile(out) as zf:
        names = set(zf.namelist())
    assert "onnxruntime/__init__.py" in names
    assert "onnxruntime-1.28.0.dist-info/METADATA" in names
    assert not any(".data/" in n or n.endswith(".pyc") for n in names)
    assert validate_archive(out) == []


@pytest.mark.parametrize("name, ok", [
    (ORT_WHEEL, True),
    ("onnxruntime-1.28.0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl", False),
    ("onnxruntime-1.28.0-cp312-cp312-win_amd64.whl", False),
    ("onnxruntime-1.28.0-cp312-cp312-macosx_13_0_arm64.whl", False),
    ("onnxruntime-1.28.0-cp312-cp312-manylinux_2_27_aarch64.whl", False),
    ("flatbuffers-25.2.10-py2.py3-none-any.whl", True),
    ("protobuf-6.30.0-cp39-abi3-manylinux2014_x86_64.whl", True),
])
def test_wheel_tags_must_match_the_ladder_image(name, ok):
    from scripts.package import wheel_problems

    assert (wheel_problems(Path(name)) == []) is ok


def test_wrong_python_wheel_is_refused_at_build(tmp_path, model_file):
    bad = fake_wheel(
        tmp_path / "onnxruntime-1.28.0-cp314-cp314-manylinux_2_27_x86_64.whl",
        {"onnxruntime/__init__.py": ""},
    )
    report = build(tmp_path / "out.zip", root=PROJECT_ROOT, model=model_file, wheels=(bad,))
    assert any("3.12" in e for e in report.errors)


def test_validate_flags_a_foreign_python_extension(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr(ENTRY_FILE, "")
        zf.writestr("onnxruntime/capi/x.cpython-314-x86_64-linux-gnu.so", b"")
    assert any("3.12" in e for e in validate_archive(bad))


def test_validate_flags_a_model_without_runtime(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr(ENTRY_FILE, "")
        zf.writestr("models/policy.onnx", b"")
    assert any("onnxruntime" in e for e in validate_archive(bad))
    assert validate_archive(bad, allow_missing_runtime=True) == []


def test_model_and_no_model_conflict(tmp_path, model_file):
    report = build(tmp_path / "o.zip", root=PROJECT_ROOT, model=model_file, no_model=True)
    assert not report.ok


def test_smoke_test_loads_the_bot_from_a_clean_directory(archive: Path):
    """Imports ``run`` and the bot from the unpacked archive with ``python -I``.

    Skipped where burnysc2 is not installed (the bot imports ``sc2``).
    """
    pytest.importorskip("sc2")
    from scripts.package import smoke_problems, smoke_test

    result = smoke_test(archive)
    assert result["returncode"] == 0, result.get("stderr")
    assert result["model_present"] is False  # scripted-only archive
    assert result["ladder_entry_ok"] is True
    assert smoke_problems(result, expect_policy=False) == []
    assert not result["dir"].startswith(str(PROJECT_ROOT))


def test_smoke_problems_reports_a_ladder_entry_that_does_not_start():
    """Importing ``run`` was never enough: the ladder path used to fail at launch."""
    from scripts.package import smoke_problems

    loaded = {"returncode": 0, "policy_loaded": True, "inference_ok": True}
    probs = smoke_problems(loaded, expect_policy=True)
    assert len(probs) == 1 and "ladder" in probs[0]
    assert smoke_problems({**loaded, "ladder_entry_ok": True}, expect_policy=True) == []


def test_smoke_problems_reports_a_policy_that_did_not_load():
    from scripts.package import smoke_problems

    probs = smoke_problems({"returncode": 0, "policy_loaded": False, "onnxruntime": None},
                           expect_policy=True)
    assert probs and "did not load" in probs[0]
    assert smoke_problems({"returncode": 1, "stderr": "boom"}, expect_policy=False)
