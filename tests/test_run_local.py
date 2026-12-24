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


# --------------------------------------------------------------------------
# replay size
# --------------------------------------------------------------------------


class _FakeSession:
    def __init__(self):
        self.calls = []

    def ws_connect(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return "connection"


def test_local_play_lifts_the_websocket_message_limit(monkeypatch):
    """A 40-minute game produced a 4.5 MB replay that the 4 MiB default refused."""
    import aiohttp

    monkeypatch.setattr(aiohttp, "ClientSession", _FakeSession)
    run.lift_ws_message_limit()
    session = aiohttp.ClientSession()
    assert session.ws_connect("ws://x", timeout=120) == "connection"
    assert session.calls == [("ws://x", {"timeout": 120, "max_msg_size": 0})]


def test_an_explicit_message_limit_is_kept(monkeypatch):
    import aiohttp

    monkeypatch.setattr(aiohttp, "ClientSession", _FakeSession)
    run.lift_ws_message_limit()
    session = aiohttp.ClientSession()
    session.ws_connect("ws://x", max_msg_size=123)
    assert session.calls[0][1]["max_msg_size"] == 123


def test_lifting_the_limit_twice_wraps_only_once(monkeypatch):
    import aiohttp

    monkeypatch.setattr(aiohttp, "ClientSession", _FakeSession)
    run.lift_ws_message_limit()
    wrapped = aiohttp.ClientSession.ws_connect
    run.lift_ws_message_limit()
    assert aiohttp.ClientSession.ws_connect is wrapped


# --------------------------------------------------------------------------
# ladder entry point
# --------------------------------------------------------------------------

LADDER_ARGV = ["--GamePort", "5677", "--StartPort", "5690",
               "--LadderServer", "10.0.0.7", "--OpponentId", "abc123"]


def test_ladder_ports_follow_the_start_port_convention():
    """Both bots derive the ports from --StartPort; a different layout cannot join."""
    pytest.importorskip("sc2")
    config = run.ladder_portconfig(5690)
    assert config.shared == 5691
    assert config.server == [5692, 5693]
    assert config.players == [[5694, 5695]]


def test_the_ladder_command_line_reaches_the_ladder_launcher(monkeypatch):
    """The match runner's own arguments used to be rejected by argparse."""
    seen = {}
    monkeypatch.setattr(run, "_run_ladder", lambda *args: seen.setdefault("args", args))
    monkeypatch.setattr(run, "_run_local", lambda *a, **k: pytest.fail("ran a local game"))
    assert run.main(LADDER_ARGV) == 0
    assert seen["args"] == (5677, 5690, "10.0.0.7", "abc123", False)


def test_ladder_options_the_bot_does_not_know_are_ignored(monkeypatch):
    """An argument error on the ladder is a forfeit, so extras must not be fatal."""
    seen = {}
    monkeypatch.setattr(run, "_run_ladder", lambda *args: seen.setdefault("args", args))
    argv = LADDER_ARGV + ["--RealTime", "--ComputerRace", "Zerg", "--SomethingNew", "1"]
    assert run.main(argv) == 0
    assert seen["args"] == (5677, 5690, "10.0.0.7", "abc123", True)


def test_a_typo_in_a_local_run_is_still_an_error(monkeypatch):
    monkeypatch.setattr(run, "_run_local", lambda *a, **k: pytest.fail("ran a local game"))
    with pytest.raises(SystemExit) as exit_info:
        run.main(["--local", "--dificulty", "Hard"])
    assert exit_info.value.code == 2


def test_no_arguments_explains_itself_instead_of_crashing(monkeypatch, capsys):
    monkeypatch.setattr(run, "_run_ladder", lambda *a: pytest.fail("joined without ports"))
    with pytest.raises(SystemExit) as exit_info:
        run.main([])
    assert exit_info.value.code == 2
    assert "--local" in capsys.readouterr().err


def test_the_ladder_launcher_joins_the_game_the_ladder_created(monkeypatch):
    """Runs the real ``_run_ladder`` against the installed python-sc2.

    Only the network call is replaced, and ``monkeypatch.setattr`` refuses to
    replace a name the library does not have -- which is how the previous
    launcher failed: it imported ``sc2.main.run_ladder_game``, which never existed.
    """
    main_module = pytest.importorskip("sc2.main")
    from sc2.data import Race

    from bot.hybrid_bot import TerranHybridBot

    seen = {}

    async def fake_play(ws_connection, player, realtime, portconfig, **kwargs):
        seen.update(url=ws_connection, player=player, realtime=realtime,
                    portconfig=portconfig, kwargs=kwargs)
        return "Victory"

    monkeypatch.setattr(main_module, "play_from_websocket", fake_play)
    run._run_ladder(5677, 5690, "10.0.0.7", "abc123", True)

    assert seen["url"] == "ws://10.0.0.7:5677/sc2api"
    assert seen["realtime"] is True
    assert seen["kwargs"] == {}
    assert seen["player"].race == Race.Terran
    assert isinstance(seen["player"].ai, TerranHybridBot)
    assert seen["player"].ai.opponent_id == "abc123"
    assert seen["portconfig"].server == [5692, 5693]
    assert seen["portconfig"].players == [[5694, 5695]]


def test_the_ladder_server_defaults_to_this_machine(monkeypatch):
    main_module = pytest.importorskip("sc2.main")
    seen = {}

    async def fake_play(ws_connection, player, realtime, portconfig, **kwargs):
        seen["url"] = ws_connection

    monkeypatch.setattr(main_module, "play_from_websocket", fake_play)
    run._run_ladder(5677, 5690)
    assert seen["url"] == "ws://127.0.0.1:5677/sc2api"
