"""Tests for the local-launch helpers in ``run.py``.

These cover the two things that stopped a first game on Windows from starting:
finding a map without touching the game's install directory, and finding the
game at all when it is not where python-sc2 expects. None of them need
StarCraft II.
"""

from __future__ import annotations

import io
import itertools
import os
import socket
import sys
import threading
import time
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
        from s2clientprotocol import sc2api_pb2 as sc_pb

        return sc_pb.Response(ping=sc_pb.ResponsePing(game_version="4.10.0", base_build=75689))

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

    launched = []

    class _Process:
        def __init__(self, **options):
            launched.append(options)

        async def __aenter__(self):
            return server

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(process_module, "SC2Process", _Process)
    return launched


def _fake_game(monkeypatch, result, during=None):
    """Replace the game itself; ``during`` runs where it would be played."""
    main_module = pytest.importorskip("sc2.main")
    seen = {}

    async def fake_play(ws_connection, player, realtime, portconfig, **kwargs):
        seen.update(ws=ws_connection, player=player, realtime=realtime, portconfig=portconfig,
                    kwargs=kwargs)
        if during is not None:
            during()
        return result

    monkeypatch.setattr(main_module, "play_from_websocket", fake_play)
    return seen


_next_port = itertools.count(20000, 10)


def _free_ports(count):
    """The first of ``count`` consecutive free loopback ports, never the same twice."""
    for base in _next_port:
        held = []
        try:
            for port in range(base, base + count):
                for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
                    sock = socket.socket(socket.AF_INET, kind)
                    held.append(sock)
                    sock.bind(("127.0.0.1", port))
            return base
        except OSError:
            continue
        finally:
            for sock in held:
                sock.close()


IDENTITY = {"protocol": 1, "game": "4.10.0 (build 75689)", "map": "automatonle-0a1b2c3d.SC2Map"}


@pytest.fixture
def relays():
    """Both ends of the relay on one machine; the two 'computers' differ in game ports."""
    host_game, guest_game = _free_ports(4), _free_ports(4)
    host = run.HostRelay(0, host_game, IDENTITY, address="127.0.0.1")
    guest = run.GuestRelay("127.0.0.1", host.port, guest_game, IDENTITY)
    yield host_game, guest_game, host, guest
    guest.close()
    host.close()


def _game_socket(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", port))
    sock.settimeout(5)
    return sock


def test_net_ports_are_four_consecutive_ports_from_the_base():
    """Host and guest only agree on one number, so the layout must be fixed."""
    pytest.importorskip("sc2")
    config = run.net_portconfig(15000)
    assert config.server == [15000, 15001]
    assert config.players == [[15002, 15003]]


def test_the_shared_map_name_ignores_case_and_tells_different_files_apart():
    """The game compares names only, so two files of one name must not share it."""
    name = run.net_map_name("AutomatonLE", b"map-bytes")
    assert name == run.net_map_name("automatonle", b"map-bytes")
    assert name != run.net_map_name("AutomatonLE", b"other-bytes")
    assert name.startswith("automatonle-") and name.endswith(".SC2Map")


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
    assert seen["args"] == ("10.0.0.5", "Protoss", run.NET_PORT, "AutomatonLE")
    assert seen["kwargs"] == {"replay": None}


@pytest.mark.parametrize("argv", [
    ["--host-game", "--join", "10.0.0.5"],
    ["--host-game", "--local"],
    ["--join", "10.0.0.5", "--human"],
    ["--join", "10.0.0.5", "--rase", "Zerg"],
    ["--host-game", "--net-prot", "15000"],
    ["--join", ""],
    ["--host-game", "--host-ip", ""],
    ["--join", "10.0.0.5", "--host-ip", "10.0.0.6"],
    ["--host-game", "--net-port", "99999"],
    ["--host-game", "--net-port", "80"],
    ["--host-game", "--net-port", "14383"],   # one of the game's own ports
    ["--local", "--net-port", "15000"],       # would otherwise be silently ignored
    ["--human", "--host-ip", "10.0.0.5"],
])
def test_contradictory_or_misspelt_network_options_are_errors(monkeypatch, argv):
    for name in ("_run_net_host", "_run_net_join", "_run_local", "_run_ladder"):
        monkeypatch.setattr(run, name, lambda *a, **k: pytest.fail("started a game"))
    with pytest.raises(SystemExit) as exit_info:
        run.main(argv)
    assert exit_info.value.code == 2


@pytest.mark.parametrize("extra", [
    ["--ho", "x", "--j", "10.0.0.5", "--host", "y"],   # prefixes of ours must stay unknown
    ["--net-port", "1"],
    ["--host-ip", "10.0.0.5"],
    ["--join", "10.0.0.5"],
    ["--host-game"],
])
def test_a_ladder_match_is_played_whatever_else_is_passed(monkeypatch, extra):
    """An argument error, or joining some other game, forfeits the match."""
    seen = {}
    monkeypatch.setattr(run, "_run_ladder", lambda *args: seen.setdefault("args", args))
    for name in ("_run_net_host", "_run_net_join", "_run_local"):
        monkeypatch.setattr(run, name, lambda *a, **k: pytest.fail("not the ladder"))
    assert run.main(LADDER_ARGV + extra) == 0
    assert seen["args"] == (5677, 5690, "10.0.0.7", "abc123", False)


def test_packets_reach_the_other_game_from_the_port_it_expects(relays):
    """Each game must see the other one on its own loopback, sizes and order intact."""
    host_game, guest_game, _, _ = relays
    with _game_socket(host_game) as creator, _game_socket(guest_game + 2) as joiner:
        for payload in (b"", b"a", b"x" * 1400, bytes(range(256)) * 200):
            joiner.sendto(payload, ("127.0.0.1", guest_game))
            assert creator.recvfrom(65535) == (payload, ("127.0.0.1", host_game + 2))
            creator.sendto(payload + b"!", ("127.0.0.1", host_game + 2))
            assert joiner.recvfrom(65535) == (payload + b"!", ("127.0.0.1", guest_game))


def test_the_joining_games_tcp_connection_reaches_the_creator(relays):
    host_game, guest_game, _, _ = relays
    with socket.create_server(("127.0.0.1", host_game + 1)) as creator:
        creator.settimeout(5)
        with socket.create_connection(("127.0.0.1", guest_game + 1), timeout=5) as joiner:
            game, _ = creator.accept()
            with game:
                game.settimeout(5)
                big = b"m" * 300_000
                threading.Thread(target=joiner.sendall, args=(big,), daemon=True).start()
                assert run._read_exactly(game, len(big)) == big
                game.sendall(b"answer")
                assert run._read_exactly(joiner, 6) == b"answer"
                joiner.shutdown(socket.SHUT_WR)
                assert game.recv(1) == b""  # the end of one side is passed on


@pytest.mark.parametrize("key, other, hint", [
    ("protocol", 2, "run.py"),
    ("game", "5.0.16 (build 99999)", "versions of StarCraft II"),
    ("map", "automatonle-ffffffff.SC2Map", "different map files"),
])
def test_a_guest_that_cannot_play_is_told_why_and_the_host_keeps_waiting(key, other, hint):
    host = run.HostRelay(0, _free_ports(4), IDENTITY, address="127.0.0.1")
    try:
        with pytest.raises(run.NetLinkError) as refused:
            run.GuestRelay("127.0.0.1", host.port, _free_ports(4), {**IDENTITY, key: other})
        message = str(refused.value)
        assert hint in message and str(other) in message and str(IDENTITY[key]) in message
        run.GuestRelay("127.0.0.1", host.port, _free_ports(4), IDENTITY).close()
    finally:
        host.close()


def test_a_second_guest_is_refused_until_the_first_leaves(relays):
    _, _, host, guest = relays
    with pytest.raises(run.NetLinkError, match="already joined"):
        run.GuestRelay("127.0.0.1", host.port, _free_ports(4), IDENTITY)
    guest.close()
    for _ in range(50):
        try:
            run.GuestRelay("127.0.0.1", host.port, _free_ports(4), IDENTITY).close()
            return
        except run.NetLinkError:
            time.sleep(0.1)
    pytest.fail("the host never let the next guest in")


def test_a_stream_without_the_guests_token_never_reaches_the_game(relays):
    """The port is open to the whole network; the game behind it must not be."""
    host_game, _, host, _ = relays
    with socket.create_server(("127.0.0.1", host_game + 1)) as creator:
        creator.settimeout(0.5)
        for hello in ({"kind": "stream", "token": "guess"}, {"kind": "stream"}):
            with socket.create_connection(("127.0.0.1", host.port), timeout=5) as stranger:
                run._send_message(stranger, hello)
                assert stranger.recv(1) == b""
        with pytest.raises(TimeoutError):
            creator.accept()


@pytest.mark.parametrize("noise", [b"GET / HTTP/1.1\r\n\r\n", b"[]\n", b"x" * 5000, b""])
def test_something_else_connecting_does_not_disturb_the_host(noise):
    host = run.HostRelay(0, _free_ports(4), IDENTITY, address="127.0.0.1")
    try:
        with socket.create_connection(("127.0.0.1", host.port), timeout=5) as stranger:
            stranger.sendall(noise)
        run.GuestRelay("127.0.0.1", host.port, _free_ports(4), IDENTITY).close()
    finally:
        host.close()


def test_an_address_nobody_answers_at_is_an_error_not_a_wait():
    with pytest.raises(run.NetLinkError, match="Cannot reach 127.0.0.1 port"):
        run.GuestRelay("127.0.0.1", _free_ports(1), _free_ports(4), IDENTITY)


def test_joining_on_the_hosts_own_computer_points_to_human(relays):
    _, guest_game, host, _ = relays
    with pytest.raises(run.NetLinkError, match="--human"):
        run.GuestRelay("127.0.0.1", host.port, guest_game, IDENTITY)


def test_a_refused_join_stops_with_the_reason(monkeypatch):
    """The library ignores the refusal and dies later with 'Not in a game'."""
    import asyncio

    client_module = pytest.importorskip("sc2.client")
    from s2clientprotocol import sc2api_pb2 as sc_pb
    from sc2.data import Race

    async def refuse(self, **kwargs):
        error = sc_pb.ResponseJoinGame.Error.Value("MapDoesNotExist")
        return sc_pb.Response(join_game=sc_pb.ResponseJoinGame(error=error, error_details="x.SC2Map"))

    monkeypatch.setattr(client_module.Client, "_execute", refuse)

    async def use():
        with run.report_refused_join():
            await client_module.Client(object()).join_game(
                race=Race.Zerg, portconfig=run.net_portconfig(15000)
            )

    with pytest.raises(SystemExit) as exit_info:
        asyncio.run(use())
    assert "MapDoesNotExist" in str(exit_info.value) and "x.SC2Map" in str(exit_info.value)
    assert client_module.Client._execute is refuse  # restored afterwards


def test_the_map_is_uploaded_to_the_client_under_the_shared_name(monkeypatch):
    """A path on the host's disk means nothing on the guest's computer."""
    import asyncio

    pytest.importorskip("sc2")
    server = _FakeServer()
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())
    shared = asyncio.run(run._hand_map_to_client(server, "AutomatonLE"))
    assert shared == run.net_map_name("AutomatonLE", b"map-bytes")
    (request,) = server.saved
    assert request.map_path == shared
    assert request.map_data == b"map-bytes"


def test_a_map_the_client_refuses_is_reported(monkeypatch):
    import asyncio

    pytest.importorskip("sc2")
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())
    with pytest.raises(SystemExit) as exit_info:
        asyncio.run(run._hand_map_to_client(_FakeServer(save_error=True), "AutomatonLE"))
    assert "InvalidMapData" in str(exit_info.value)


def test_the_host_creates_a_two_player_game_and_lets_a_matching_guest_in(
    monkeypatch, tmp_path, capsys
):
    pytest.importorskip("sc2")
    from sc2.data import Race
    from sc2.player import Bot, Human

    from bot.hybrid_bot import TerranHybridBot

    server = _FakeServer()
    _fake_sc2process(monkeypatch, server)
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())
    monkeypatch.setattr(run, "NET_GAME_PORT", _free_ports(4))
    port = _free_ports(1)
    shared = run.net_map_name("AutomatonLE", b"map-bytes")

    def guest_connects():  # while the host waits inside its join request
        identity = {"protocol": run.NET_PROTOCOL, "game": "4.10.0 (build 75689)", "map": shared}
        run.GuestRelay("127.0.0.1", port, _free_ports(4), identity).close()

    seen = _fake_game(monkeypatch, "Victory", during=guest_connects)
    replay = tmp_path / "out" / "game.SC2Replay"
    run._run_net_host("AutomatonLE", "10.0.0.5", port, replay=str(replay))

    game_map, players, realtime = server.created
    # A bare relative name, never the path on this disk.
    assert game_map.relative_path == Path(shared)
    assert server.saved[0].map_path == shared
    assert realtime is True
    assert isinstance(players[0], Bot) and isinstance(players[0].ai, TerranHybridBot)
    assert isinstance(players[1], Human)
    assert seen["ws"] is server._ws
    assert seen["player"] is players[0] and seen["player"].race == Race.Terran
    assert seen["realtime"] is True
    assert seen["portconfig"].server == [run.NET_GAME_PORT, run.NET_GAME_PORT + 1]
    assert seen["kwargs"] == {"save_replay_as": str(replay.resolve()), "should_close": False}
    assert replay.parent.is_dir()
    out = capsys.readouterr().out
    assert f"python run.py --join 10.0.0.5 --map AutomatonLE --net-port {port} --race" in out
    assert "Replay:" not in out  # the fake game wrote no file
    with pytest.raises(OSError):  # the port is closed again
        socket.create_connection(("127.0.0.1", port), timeout=1).close()


def test_the_host_prints_the_detected_address_when_none_is_given(monkeypatch, capsys):
    pytest.importorskip("sc2")
    _fake_sc2process(monkeypatch, _FakeServer())
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())
    monkeypatch.setattr(run, "detect_lan_ip", lambda: "192.168.7.7")
    _fake_game(monkeypatch, "Victory")
    run._run_net_host("AutomatonLE", None, _free_ports(1))
    assert "--join 192.168.7.7 " in capsys.readouterr().out


def test_a_port_already_in_use_is_reported(monkeypatch):
    pytest.importorskip("sc2")
    _fake_sc2process(monkeypatch, _FakeServer())
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())
    _fake_game(monkeypatch, "Victory", during=lambda: pytest.fail("played without a link"))
    with socket.create_server(("0.0.0.0", 0)) as taken:
        with pytest.raises(SystemExit) as exit_info:
            run._run_net_host("AutomatonLE", "10.0.0.5", taken.getsockname()[1])
    assert "--net-port" in str(exit_info.value)


@pytest.mark.parametrize("side", ["host", "join"])
def test_a_missing_map_is_reported_before_the_game_is_started(monkeypatch, side):
    process_module = pytest.importorskip("sc2.sc2process")

    def missing(name):
        raise SystemExit(f"Map '{name}' not found")

    monkeypatch.setattr(run, "_resolve_map", missing)
    monkeypatch.setattr(process_module, "SC2Process", lambda *a, **k: pytest.fail("started the game"))
    with pytest.raises(SystemExit, match="not found"):
        if side == "host":
            run._run_net_host("Nowhere", "10.0.0.5", 15000)
        else:
            run._run_net_join("10.0.0.5", "Zerg", 15000, "Nowhere")


def test_closing_the_game_early_ends_with_one_line(monkeypatch):
    """Ctrl+C makes python-sc2 kill the game; the broken connection is not a crash."""
    pytest.importorskip("sc2")
    aiohttp = pytest.importorskip("aiohttp")

    def closed():
        raise aiohttp.ClientConnectionError("Cannot write to closing transport")

    _fake_sc2process(monkeypatch, _FakeServer())
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())
    _fake_game(monkeypatch, None, during=closed)
    with pytest.raises(SystemExit, match="closed before it finished"):
        run._run_net_host("AutomatonLE", "10.0.0.5", _free_ports(1))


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


def test_a_human_plays_full_screen_and_the_bot_does_not(monkeypatch):
    """In a window the mouse cannot reach the top and bottom edges to scroll."""
    main_module = pytest.importorskip("sc2.main")
    from sc2.player import Human

    seen = {}
    monkeypatch.setattr(run, "_resolve_map", lambda name: name)
    monkeypatch.setattr(main_module, "run_game", lambda m, players, **kw: seen.update(players=players, **kw))
    run._run_local("AutomatonLE", "Hard", False, "Protoss", versus_human=True)

    human, bot = seen["players"]
    assert isinstance(human, Human) and human.fullscreen is True
    assert bot.fullscreen is False
    assert seen["realtime"] is True


def test_the_guest_uploads_its_own_map_and_joins_as_a_human_without_the_bot(monkeypatch):
    """The friend's computer has no model and no onnxruntime."""
    pytest.importorskip("sc2")
    from sc2.data import Race
    from sc2.player import Human

    server = _FakeServer()
    launched = _fake_sc2process(monkeypatch, server)
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())
    monkeypatch.setitem(sys.modules, "bot.hybrid_bot", None)  # importing it now raises
    monkeypatch.setattr(run, "NET_GAME_PORT", _free_ports(4))
    shared = run.net_map_name("AutomatonLE", b"map-bytes")
    identity = {"protocol": run.NET_PROTOCOL, "game": "4.10.0 (build 75689)", "map": shared}
    seen = _fake_game(monkeypatch, "Defeat")
    host = run.HostRelay(0, _free_ports(4), identity, address="127.0.0.1")
    try:
        run._run_net_join("127.0.0.1", "Protoss", host.port, "automatonLE")
    finally:
        host.close()

    assert server.created is None  # only the host creates the game
    assert launched == [{"fullscreen": True}]
    assert [request.map_path for request in server.saved] == [shared]
    assert seen["ws"] is server._ws
    assert isinstance(seen["player"], Human) and seen["player"].race == Race.Protoss
    assert seen["realtime"] is True
    assert seen["portconfig"].server == [run.NET_GAME_PORT, run.NET_GAME_PORT + 1]
    assert seen["portconfig"].players == [[run.NET_GAME_PORT + 2, run.NET_GAME_PORT + 3]]
    assert seen["kwargs"] == {"save_replay_as": None, "should_close": False}


def test_the_guest_stops_with_the_reason_when_the_host_cannot_be_reached(monkeypatch):
    pytest.importorskip("sc2")
    _fake_sc2process(monkeypatch, _FakeServer())
    monkeypatch.setattr(run, "_resolve_map", lambda name: _FakeMap())
    monkeypatch.setattr(run, "NET_GAME_PORT", _free_ports(4))
    _fake_game(monkeypatch, None, during=lambda: pytest.fail("joined nothing"))
    with pytest.raises(SystemExit, match="Cannot reach 127.0.0.1"):
        run._run_net_join("127.0.0.1", "Zerg", _free_ports(1), "AutomatonLE")


def test_a_replay_is_only_announced_when_the_game_wrote_one(tmp_path, capsys):
    pytest.importorskip("sc2")
    replay = tmp_path / "game.SC2Replay"

    def finish(result):
        async def play():
            return result

        run._finish_net_game(play, str(replay))

    finish("Victory")                                   # a result but no file
    replay.write_bytes(b"x")
    finish(None)                                        # an old file but no result
    assert "Replay:" not in capsys.readouterr().out
    finish("Victory")
    assert f"Replay: {replay}" in capsys.readouterr().out


def test_detect_lan_ip_returns_an_ipv4_address_or_none():
    address = run.detect_lan_ip()
    assert address is None or len(address.split(".")) == 4


# --------------------------------------------------------------------------
# the player's own hotkeys and options
# --------------------------------------------------------------------------


def _write(path: Path, text: str, age: float = 0.0) -> Path:
    _touch(path).write_text(text, encoding="utf-8")
    then = time.time() - age
    os.utime(path, (then, then))
    return path


def test_the_account_settings_are_carried_over_without_the_private_ones(tmp_path):
    _write(tmp_path / "Accounts/1/Variables.txt", "hotkeyprofile=2_GridLeftSide\n", age=500)
    _write(tmp_path / "Accounts/2/Variables.txt",
           "\ufeffhotkeyprofile=My Keys\nQuickCastMode=1\nlastplayername=someone\nwidth=800\nshowalerts=\n")
    _write(tmp_path / "Accounts/2/Hotkeys/My Keys.SC2Hotkeys", "keys")
    _write(tmp_path / "Accounts/1/Hotkeys/Other.SC2Hotkeys", "other account")

    assert run.player_settings(tmp_path) == {"hotkeyprofile": "My Keys", "QuickCastMode": "1"}
    assert [p.name for p in (tmp_path / "Hotkeys").iterdir()] == ["My Keys.SC2Hotkeys"]


def test_an_older_hotkey_file_does_not_replace_the_players(tmp_path):
    _write(tmp_path / "Accounts/1/Hotkeys/Mine.SC2Hotkeys", "old", age=500)
    kept = _write(tmp_path / "Hotkeys/Mine.SC2Hotkeys", "edited here")
    run.player_settings(tmp_path)
    assert kept.read_text() == "edited here"
    _write(tmp_path / "Accounts/1/Hotkeys/Mine.SC2Hotkeys", "newer", age=-5)
    run.player_settings(tmp_path)
    assert kept.read_text() == "newer"


def test_the_last_edited_hotkeys_are_used_only_when_nothing_says_which(tmp_path):
    assert run.player_settings(tmp_path) == {}
    _write(tmp_path / "Accounts/1/Hotkeys/First.SC2Hotkeys", "", age=500)
    _write(tmp_path / "Accounts/1/Hotkeys/Second.SC2Hotkeys", "")
    assert run.player_settings(tmp_path) == {"hotkeyprofile": "Second"}
    shared = _write(tmp_path / "Variables.txt", "hotkeyprofile=0_Default\n")
    assert run.player_settings(tmp_path) == {}
    shared.unlink()
    _write(tmp_path / "Accounts/1/Variables.txt", "music=false\n")  # the default is not written down
    assert run.player_settings(tmp_path) == {"music": "false"}


def test_a_value_that_cannot_be_an_argument_is_left_out(tmp_path):
    _write(tmp_path / "Accounts/1/Variables.txt", "music=false\0\nsound=true\n")
    assert run.player_settings(tmp_path) == {"sound": "true"}


def test_a_name_with_a_wide_space_is_kept(tmp_path):
    _write(tmp_path / "Accounts/1/Variables.txt", "hotkeyprofile=\u6211\u7684\u3000\u9375\u4f4d\n")
    assert run.player_settings(tmp_path) == {"hotkeyprofile": "\u6211\u7684\u3000\u9375\u4f4d"}


def test_a_read_only_hotkey_file_can_still_be_updated(tmp_path):
    source = _write(tmp_path / "Accounts/1/Hotkeys/Mine.SC2Hotkeys", "first", age=500)
    source.chmod(0o444)
    run.player_settings(tmp_path)
    source.chmod(0o644)
    _write(source, "second")
    run.player_settings(tmp_path)
    assert (tmp_path / "Hotkeys/Mine.SC2Hotkeys").read_text() == "second"
    assert [p.name for p in (tmp_path / "Hotkeys").iterdir()] == ["Mine.SC2Hotkeys"]


def test_an_unreadable_shared_file_costs_only_the_guess_from_it(monkeypatch, tmp_path):
    _write(tmp_path / "Accounts/1/Hotkeys/Mine.SC2Hotkeys", "keys")
    _write(tmp_path / "Variables.txt", "x=1\n")

    def locked(path):
        raise PermissionError(path)

    monkeypatch.setattr(run, "_read_variables", locked)
    assert run.player_settings(tmp_path) == {}
    assert (tmp_path / "Hotkeys/Mine.SC2Hotkeys").exists()


BUILD_INFO = "Active!DEC:1|Tags!STRING:0|Version!STRING:0\n1|{}|5.0.17.98745\n"


@pytest.mark.parametrize("tags, locale", [
    ("Windows KR? acct-TWN? zhTW speech?:Windows KR? acct-TWN? zhTW text?", "zhTW"),
    ("Windows US? enUS speech?:Windows US? enUS text?", "enUS"),
    ("Windows deDE text?:Windows frFR text?", None),
    ("", None),
])
def test_the_installed_language_is_read_from_the_build_info(tmp_path, tags, locale):
    assert run.installed_locale(tmp_path) is None
    _write(tmp_path / ".build.info", BUILD_INFO.format(tags))
    assert run.installed_locale(tmp_path) == locale


def test_every_game_is_started_in_the_installed_language(monkeypatch, tmp_path):
    process = pytest.importorskip("sc2.sc2process").SC2Process
    started = []
    monkeypatch.setattr(process, "_launch", lambda self: started.append(dict(self._arguments)))
    monkeypatch.setenv("SC2PATH", str(tmp_path))
    run.use_installed_locale()
    process(port=1, fullscreen=False)._launch()
    _write(tmp_path / ".build.info", BUILD_INFO.format("zhTW text?"))
    run.use_installed_locale()
    process(port=1, fullscreen=False)._launch()
    assert started == [
        {"-displayMode": "0"},
        {"-displayMode": "0", "-localeiddata": "zhTW", "-localeidassets": "zhTW"},
    ]


def test_a_failed_copy_costs_only_that_file(monkeypatch, tmp_path, capsys):
    _write(tmp_path / "Accounts/1/Variables.txt", "sound=true\n")
    _write(tmp_path / "Accounts/1/Hotkeys/Bad.SC2Hotkeys", "keys")
    _write(tmp_path / "Accounts/1/Hotkeys/Good.SC2Hotkeys", "keys")
    copy = run.shutil.copyfile

    def full_disk(source, target):
        copy(source, target)
        if source.name.startswith("Bad"):
            raise OSError("disk full")

    monkeypatch.setattr(run.shutil, "copyfile", full_disk)
    assert run.player_settings(tmp_path) == {"sound": "true"}
    assert [p.name for p in (tmp_path / "Hotkeys").iterdir()] == ["Good.SC2Hotkeys"]
    assert "Bad.SC2Hotkeys" in capsys.readouterr().out


def test_a_name_the_console_cannot_show_does_not_stop_the_game(monkeypatch):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp950"))
    run._tell("hotkeys: \ub2e8\ucd95\ud0a4")
    assert raw.getvalue().strip() == b"hotkeys: ???"


def test_only_the_humans_game_is_started_with_them(monkeypatch, tmp_path):
    process = pytest.importorskip("sc2.sc2process").SC2Process
    started = []
    monkeypatch.setattr(process, "_launch", lambda self: started.append(dict(self._arguments)))
    monkeypatch.setattr(run, "player_settings_dir", lambda: tmp_path)
    _write(tmp_path / "Accounts/1/Variables.txt", "hotkeyprofile=2_GridLeftSide\n")
    run.carry_player_settings()
    process(port=1, fullscreen=True)._launch()
    process(port=1, fullscreen=False)._launch()
    assert started == [{"-displayMode": "1", "-hotkeyprofile": "2_GridLeftSide"}, {"-displayMode": "0"}]


def test_the_settings_are_carried_over_when_a_person_plays(monkeypatch):
    calls = []
    monkeypatch.setattr(run, "carry_player_settings", lambda: calls.append("settings"))
    monkeypatch.setattr(run, "_run_local", lambda *a, **kw: calls.append("local"))
    monkeypatch.setattr(run, "_run_net_join", lambda *a, **kw: calls.append("join"))
    run.main(["--human"])
    run.main(["--join", "10.0.0.5"])
    run.main(["--local"])
    assert calls == ["settings", "local", "settings", "join", "local"]


def test_a_replay_is_added_to_the_list_of_the_account_last_used(tmp_path):
    replay = tmp_path / "out" / "game.SC2Replay"
    _write(replay, "replay")
    docs = tmp_path / "docs"
    assert run.list_replay_in_game(replay, None) == []
    assert run.list_replay_in_game(replay, docs) == []
    _write(docs / "Accounts/1/Variables.txt", "a=1\n", age=500)
    _write(docs / "Accounts/2/Variables.txt", "a=1\n")
    (docs / "Accounts/1/3-S2-1-11").mkdir()
    (docs / "Accounts/2/3-S2-1-22").mkdir()
    (docs / "Accounts/2/Hotkeys").mkdir()
    copy = docs / "Accounts/2/3-S2-1-22/Replays/Multiplayer/game.SC2Replay"
    assert run.list_replay_in_game(replay, docs) == [copy]
    assert copy.read_text() == "replay"
    assert run.list_replay_in_game(tmp_path / "missing.SC2Replay", docs) == []


def test_a_replay_is_listed_for_an_account_without_settings(tmp_path):
    replay = _write(tmp_path / "game.SC2Replay", "replay")
    (tmp_path / "docs/Accounts/1/3-S2-1-11").mkdir(parents=True)
    copies = run.list_replay_in_game(replay, tmp_path / "docs")
    assert copies == [tmp_path / "docs/Accounts/1/3-S2-1-11/Replays/Multiplayer/game.SC2Replay"]
