"""Tests for the local-launch helpers in ``run.py``.

These cover the two things that stopped a first game on Windows from starting:
finding a map without touching the game's install directory, and finding the
game at all when it is not where python-sc2 expects. None of them need
StarCraft II.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import run  # noqa: E402


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


# --------------------------------------------------------------------------
# project-local maps
# --------------------------------------------------------------------------


def test_finds_a_map_in_a_nested_pack_folder(tmp_path):
    wanted = _touch(tmp_path / "Ladder2019Season1" / "AutomatonLE.SC2Map")
    assert run.find_project_map("AutomatonLE", tmp_path) == wanted


def test_map_lookup_ignores_case(tmp_path):
    wanted = _touch(tmp_path / "melee" / "flat64.sc2map")
    assert run.find_project_map("Flat64", tmp_path) == wanted


def test_a_missing_map_is_none_not_an_exception(tmp_path):
    _touch(tmp_path / "Melee" / "Flat64.SC2Map")
    assert run.find_project_map("AutomatonLE", tmp_path) is None


def test_a_missing_maps_folder_is_none(tmp_path):
    assert run.find_project_map("AutomatonLE", tmp_path / "does-not-exist") is None


def test_only_map_files_match(tmp_path):
    """A replay or note that happens to share the map's name is not a map."""
    _touch(tmp_path / "AutomatonLE.SC2Replay")
    _touch(tmp_path / "AutomatonLE.txt")
    assert run.find_project_map("AutomatonLE", tmp_path) is None


def test_a_directory_named_like_a_map_does_not_match(tmp_path):
    (tmp_path / "AutomatonLE.SC2Map").mkdir()
    assert run.find_project_map("AutomatonLE", tmp_path) is None


# --------------------------------------------------------------------------
# locating the game
# --------------------------------------------------------------------------


def test_an_explicit_sc2path_is_never_overridden(monkeypatch):
    monkeypatch.setenv("SC2PATH", "/somewhere/explicit")
    monkeypatch.setattr(run, "windows_sc2_install", lambda: "/from/registry")
    run.ensure_sc2_path()
    assert run.os.environ["SC2PATH"] == "/somewhere/explicit"


def test_the_registry_install_is_used_when_nothing_is_set(monkeypatch):
    monkeypatch.delenv("SC2PATH", raising=False)
    monkeypatch.setattr(run, "windows_sc2_install", lambda: "D:/Games/StarCraft II")
    run.ensure_sc2_path()
    assert run.os.environ["SC2PATH"] == "D:/Games/StarCraft II"


def test_nothing_is_set_when_the_game_cannot_be_found(monkeypatch):
    """Leave python-sc2's own fallback and error message in charge."""
    monkeypatch.delenv("SC2PATH", raising=False)
    monkeypatch.setattr(run, "windows_sc2_install", lambda: None)
    run.ensure_sc2_path()
    assert "SC2PATH" not in run.os.environ


@pytest.mark.skipif(sys.platform == "win32", reason="registry lookup is Windows-only")
def test_registry_lookup_is_a_no_op_off_windows():
    """The ladder runs on Linux; this path must never import winreg there."""
    assert run.windows_sc2_install() is None
