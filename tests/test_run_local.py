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


# --------------------------------------------------------------------------
# a game across two computers
# --------------------------------------------------------------------------


class _FakeMap:
    path = Path("/somewhere/on/this/disk/AutomatonLE.SC2Map")
    data = b"map-bytes"


class _FakeServer:
    """Stands in for the Controller a started StarCraft II hands back."""

    def __init__(self, create_error: bool = False, save_error: bool = False):
        self._ws = object()
        self.created = None
        self.saved = []
        self._create_error = create_error
        self._save_error = save_error

    async def ping(self):
        return None

    async def _execute(self, **kwargs):
        from s2clientprotocol import sc2api_pb2 as sc_pb

        self.saved.append(kwargs["save_map"])
        if self._save_error:
            return sc_pb.Response(save_map=sc_pb.ResponseSaveMap(error=1))
        return sc_pb.Response()

    async def create_game(self, game_map, players, realtime):
        from s2clientprotocol import sc2api_pb2 as sc_pb

        self.created = (game_map, players, realtime)
        if self._create_error:
            error = sc_pb.ResponseCreateGame.Error.Value("InvalidMapPath")
            return sc_pb.Response(
                create_game=sc_pb.ResponseCreateGame(error=error, error_details="no such map")
            )
        return sc_pb.Response()


def _fake_sc2process(monkeypatch, server):
    process_module = pytest.importorskip("sc2.sc2process")

    class _Process:
        async def __aenter__(self):
            return server

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(process_module, "SC2Process", _Process)


def _fake_game(monkeypatch, result):
    """Replace the network: the library's join goes through a recording ``_execute``.

    ``play_from_websocket`` is replaced by something that does what the real one
    does first -- send a join request through ``Client._execute`` -- so the
    address the launcher put on the wire can be asserted.
    """
    main_module = pytest.importorskip("sc2.main")
    client_module = pytest.importorskip("sc2.client")
    from s2clientprotocol import sc2api_pb2 as sc_pb

    seen = {}

    async def base_execute(self, **kwargs):
        return sc_pb.Response()

    async def fake_play(ws_connection, player, realtime, portconfig, **kwargs):
        request = sc_pb.RequestJoinGame()
        await client_module.Client._execute(None, join_game=request)
        seen.update(ws=ws_connection, player=player, realtime=realtime, portconfig=portconfig,
                    kwargs=kwargs, host_ip=request.host_ip)
        return result

    monkeypatch.setattr(client_module.Client, "_execute", base_execute)
    monkeypatch.setattr(main_module, "play_from_websocket", fake_play)
    return seen


def test_net_ports_are_four_consecutive_ports_from_the_base():
    """Host and guest only agree on one number, so the layout must be fixed."""
    pytest.importorskip("sc2")
    config = run.net_portconfig(15000)
    assert config.server == [15000, 15001]
    assert config.players == [[15002, 15003]]


def test_both_sides_derive_the_same_map_name_whatever_the_case():
    assert run.net_map_name("AutomatonLE") == run.net_map_name("automatonle") == "automatonle.SC2Map"


def test_host_game_reaches_the_host_launcher(monkeypatch):
    seen = {}
    monkeypatch.setattr(run, "_run_net_host", lambda *a, **k: seen.update(args=a, kwargs=k))
    monkeypatch.setattr(run, "_run_local", lambda *a, **k: pytest.fail("ran a local game"))
    monkeypatch.setattr(run, "_run_ladder", lambda *a: pytest.fail("joined the ladder"))
    argv = ["--host-game", "--map", "KairosJunctionLE", "--host-ip", "10.0.0.5",
            "--net-port", "15000", "--replay", "r.SC2Replay"]
    assert run.main(argv) == 0
    assert seen["args"] == ("KairosJunctionLE", "10.0.0.5", 15000)
    assert seen["kwargs"] == {"replay": "r.SC2Replay"}


def test_join_reaches_the_join_launcher_with_the_default_port_and_map(monkeypatch):
    seen = {}
    monkeypatch.setattr(run, "_run_net_join", lambda *a, **k: seen.update(args=a, kwargs=k))
    monkeypatch.setattr(run, "_run_ladder", lambda *a: pytest.fail("joined the ladder"))
    assert run.main(["--join", "10.0.0.5", "--race", "Protoss"]) == 0
    assert seen["args"] == ("10.0.0.5", "Protoss", run.NET_BASE_PORT, "AutomatonLE")
    assert seen["kwargs"] == {"replay": None}


@pytest.mark.parametrize("argv", [
    ["--host-game", "--join", "10.0.0.5"],
    ["--host-game", "--local"],
    ["--join", "10.0.0.5", "--human"],
    ["--join", "10.0.0.5", "--rase", "Zerg"],
    ["--host-game", "--net-prot", "15000"],
    ["--join", "my-pc"],                      # a wrong address means waiting forever
    ["--join", ""],
    ["--host-game", "--host-ip", "here"],
    ["--join", "10.0.0.5", "--host-ip", "10.0.0.6"],
    ["--host-game", "--net-port", "99999"],
    ["--host-game", "--net-port", "80"],
    ["--local", "--net-port", "15000"],       # would otherwise be silently ignored
    ["--human", "--host-ip", "10.0.0.5"],
])
def test_contradictory_or_misspelt_network_options_are_errors(monkeypatch, argv):
    for name in ("_run_net_host", "_run_net_join", "_run_local", "_run_ladder"):
        monkeypatch.setattr(run, name, lambda *a, **k: pytest.fail("started a game"))
    with pytest.raises(SystemExit) as exit_info:
        run.main(argv)
    assert exit_info.value.code == 2


def test_the_new_options_do_not_shadow_what_the_ladder_may_pass(monkeypatch):
    """A prefix of --host-game or --join used to be 'ambiguous' and forfeit the match."""
    seen = {}
    monkeypatch.setattr(run, "_run_ladder", lambda *args: seen.setdefault("args", args))
    monkeypatch.setattr(run, "_run_net_join", lambda *a, **k: pytest.fail("joined a friend"))
    assert run.main(LADDER_ARGV + ["--ho", "x", "--j", "10.0.0.5", "--host", "y"]) == 0
    assert seen["args"] == (5677, 5690, "10.0.0.7", "abc123", False)


def test_join_through_host_names_the_host_in_the_join_request_only(monkeypatch):
    """python-sc2 has no parameter for host_ip; without it the guest looks on localhost."""
    import asyncio

    client_module = pytest.importorskip("sc2.client")
    from s2clientprotocol import sc2api_pb2 as sc_pb

    sent = []

    async def record(self, **kwargs):
        sent.append(kwargs)
        return sc_pb.Response()

    monkeypatch.setattr(client_module.Client, "_execute", record)
    join = sc_pb.RequestJoinGame()
    other = sc_pb.RequestObservation()

    async def use():
        with run.join_through_host("10.0.0.5"):
            assert client_module.Client._execute is not record
            await client_module.Client._execute(None, observation=other)
            await client_module.Client._execute(None, join_game=join)

    asyncio.run(use())
    assert client_module.Client._execute is record  # restored afterwards
    assert sent == [{"observation": other}, {"join_game": join}]
    assert join.host_ip == "10.0.0.5"


def test_the_join_request_python_sc2_itself_builds_carries_the_host_address(monkeypatch):
    """Through the library's own ``Client.join_game``, not a hand-made request."""
    import asyncio

    client_module = pytest.importorskip("sc2.client")
    from s2clientprotocol import sc2api_pb2 as sc_pb
    from sc2.data import Race

    sent = []

    async def answer(self, **kwargs):
        sent.append(kwargs)
        return sc_pb.Response(join_game=sc_pb.ResponseJoinGame(player_id=2))

    monkeypatch.setattr(client_module.Client, "_execute", answer)
    client = client_module.Client(object())

    async def use():
        with run.join_through_host("10.0.0.5"):
            return await client.join_game(race=Race.Zerg, portconfig=run.net_portconfig(15000))

    assert asyncio.run(use()) == 2
    request = sent[0]["join_game"]
    assert request.host_ip == "10.0.0.5"
    assert (request.server_ports.game_port, request.server_ports.base_port) == (15000, 15001)
    assert [(p.game_port, p.base_port) for p in request.client_ports] == [(15002, 15003)]


def test_a_refused_join_stops_with_the_reason(monkeypatch):
    """The library ignores the refusal and dies later with 'Not in a game'."""
    import asyncio

    client_module = pytest.importorskip("sc2.client")
    from s2clientprotocol import sc2api_pb2 as sc_pb

    async def refuse(self, **kwargs):
        error = sc_pb.ResponseJoinGame.Error.Value("MapDoesNotExist")
        return sc_pb.Response(join_game=sc_pb.ResponseJoinGame(error=error, error_details="x.SC2Map"))

    monkeypatch.setattr(client_module.Client, "_execute", refuse)

    async def use():
        with run.join_through_host("10.0.0.5"):
            await client_module.Client._execute(None, join_game=sc_pb.RequestJoinGame())

    with pytest.raises(SystemExit) as exit_info:
        asyncio.run(use())
    assert "MapDoesNotExist" in str(exit_info.value) and "x.SC2Map" in str(exit_info.value)
    assert client_module.Client._execute is refuse


def test_a_library_that_joins_some_other_way_is_reported_not_left_waiting(monkeypatch):
    pytest.importorskip("sc2.client")
    with pytest.raises(SystemExit) as exit_info:
        with run.join_through_host("10.0.0.5"):
            pass  # a game that never sent a join request through Client._execute
    assert "host address could not be set" in str(exit_info.value)


def test_an_error_inside_the_game_is_not_replaced_by_the_missing_join_message():
    pytest.importorskip("sc2.client")
    with pytest.raises(KeyError):
        with run.join_through_host("10.0.0.5"):
            raise KeyError("the real problem")


def test_the_map_is_uploaded_to_the_client_under_the_shared_name(monkeypatch):
    """A path on the host's disk means nothing on the guest's computer."""
    import asyncio

    pytest.importorskip("sc2")
    server = _FakeServer()
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())
    assert asyncio.run(run._hand_map_to_client(server, "AutomatonLE")) == "automatonle.SC2Map"
    (request,) = server.saved
    assert request.map_path == "automatonle.SC2Map"
    assert request.map_data == b"map-bytes"


def test_a_map_the_client_refuses_is_reported(monkeypatch):
    import asyncio

    pytest.importorskip("sc2")
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())
    with pytest.raises(SystemExit) as exit_info:
        asyncio.run(run._hand_map_to_client(_FakeServer(save_error=True), "AutomatonLE"))
    assert "InvalidMapData" in str(exit_info.value)


def test_the_host_creates_a_two_player_game_and_joins_it_through_its_own_address(
    monkeypatch, tmp_path, capsys
):
    pytest.importorskip("sc2")
    from sc2.data import Race
    from sc2.player import Bot, Human

    from bot.hybrid_bot import TerranHybridBot

    server = _FakeServer()
    _fake_sc2process(monkeypatch, server)
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())
    seen = _fake_game(monkeypatch, "Victory")
    replay = tmp_path / "out" / "game.SC2Replay"
    run._run_net_host("AutomatonLE", "10.0.0.5", 15000, replay=str(replay))

    game_map, players, realtime = server.created
    # A bare relative name, never the path on this disk.
    assert game_map.relative_path == Path("automatonle.SC2Map")
    assert server.saved[0].map_path == "automatonle.SC2Map"
    assert realtime is True
    assert isinstance(players[0], Bot) and isinstance(players[0].ai, TerranHybridBot)
    assert isinstance(players[1], Human)
    assert seen["ws"] is server._ws
    assert seen["player"] is players[0] and seen["player"].race == Race.Terran
    assert seen["realtime"] is True
    assert seen["portconfig"].server == [15000, 15001]
    assert seen["portconfig"].players == [[15002, 15003]]
    assert seen["kwargs"] == {"save_replay_as": str(replay.resolve()), "should_close": False}
    assert seen["host_ip"] == "10.0.0.5"
    assert replay.parent.is_dir()
    out = capsys.readouterr().out
    assert "python run.py --join 10.0.0.5 --map AutomatonLE --net-port 15000" in out
    assert "Replay:" not in out  # the fake game wrote no file


def test_the_host_uses_the_detected_address_when_none_is_given(monkeypatch):
    pytest.importorskip("sc2")
    _fake_sc2process(monkeypatch, _FakeServer())
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())
    monkeypatch.setattr(run, "detect_lan_ip", lambda: "192.168.7.7")
    seen = _fake_game(monkeypatch, "Victory")
    run._run_net_host("AutomatonLE", None, 15000)
    assert seen["host_ip"] == "192.168.7.7"


def test_the_host_stops_with_the_reason_when_the_game_cannot_be_created(monkeypatch):
    main_module = pytest.importorskip("sc2.main")
    _fake_sc2process(monkeypatch, _FakeServer(create_error=True))
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())

    async def fake_play(*args, **kwargs):
        pytest.fail("joined a game that was never created")

    monkeypatch.setattr(main_module, "play_from_websocket", fake_play)
    with pytest.raises(SystemExit) as exit_info:
        run._run_net_host("Nowhere", "10.0.0.5", 15000)
    assert "InvalidMapPath" in str(exit_info.value)
    assert "no such map" in str(exit_info.value)


def test_the_host_asks_for_an_address_when_none_can_be_detected(monkeypatch):
    pytest.importorskip("sc2")
    monkeypatch.setattr(run, "detect_lan_ip", lambda: None)
    with pytest.raises(SystemExit) as exit_info:
        run._run_net_host("AutomatonLE", None, 15000)
    assert "--host-ip" in str(exit_info.value)


def test_the_guest_uploads_its_own_map_and_joins_as_a_human_without_the_bot(monkeypatch):
    """The friend's computer has no model and no onnxruntime."""
    pytest.importorskip("sc2")
    from sc2.data import Race
    from sc2.player import Human

    server = _FakeServer()
    _fake_sc2process(monkeypatch, server)
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())
    monkeypatch.setitem(sys.modules, "bot.hybrid_bot", None)  # importing it now raises
    seen = _fake_game(monkeypatch, "Defeat")
    run._run_net_join("10.0.0.5", "Protoss", 15000, "automatonLE")

    assert server.created is None  # only the host creates the game
    assert [request.map_path for request in server.saved] == ["automatonle.SC2Map"]
    assert seen["ws"] is server._ws
    assert isinstance(seen["player"], Human) and seen["player"].race == Race.Protoss
    assert seen["realtime"] is True
    assert seen["portconfig"].server == [15000, 15001]
    assert seen["portconfig"].players == [[15002, 15003]]
    assert seen["kwargs"] == {"save_replay_as": None, "should_close": False}
    assert seen["host_ip"] == "10.0.0.5"


def test_a_replay_is_only_announced_when_the_game_wrote_one(tmp_path, capsys):
    replay = tmp_path / "game.SC2Replay"
    run._print_net_result(None, str(replay))            # interrupted: no result, no file
    run._print_net_result("Victory", str(replay))       # result but the file is missing
    assert "Replay:" not in capsys.readouterr().out
    replay.write_bytes(b"x")
    run._print_net_result("Victory", str(replay))
    assert f"Replay: {replay}" in capsys.readouterr().out


def test_detect_lan_ip_returns_an_ipv4_address_or_none():
    address = run.detect_lan_ip()
    assert address is None or len(address.split(".")) == 4
