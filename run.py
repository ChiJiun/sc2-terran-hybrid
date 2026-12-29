#!/usr/bin/env python3
"""AI Arena ladder entry point.

This file must sit at the **root** of the submission zip: the ladder launches the
bot by invoking the entry file directly, and a nested path means it is never
found. ``scripts/package.py`` asserts that placement.

It also doubles as a local launcher against the built-in AI:

    python run.py --local --difficulty Hard --map AutomatonLE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import struct
import sys
import threading
from pathlib import Path

# Make the bundled ``bot`` package importable regardless of the working directory
# the ladder happens to use.
sys.path.insert(0, str(Path(__file__).resolve().parent))


PROJECT_ROOT = Path(__file__).resolve().parent
PROJECT_MAPS = PROJECT_ROOT / "maps"
"""Map files kept next to the code, so a local game needs nothing copied into the
StarCraft II install directory. Not part of the ladder zip: the ladder supplies
its own maps."""


def find_project_map(name: str, maps_dir: Path = PROJECT_MAPS) -> Path | None:
    """``maps_dir/**/<name>.SC2Map``, matched case-insensitively, or None.

    Case-insensitive because the same map pack is ``AutomatonLE.SC2Map`` on one
    machine and lower-cased on another, and a typo-level mismatch should not be
    the reason a first local game fails.
    """
    if not maps_dir.is_dir():
        return None
    wanted = name.lower()
    for path in sorted(maps_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".sc2map" and path.stem.lower() == wanted:
            return path
    return None


def windows_sc2_install() -> str | None:
    """The retail client's install directory from the Windows registry, or None.

    python-sc2 looks in ``Documents/StarCraft II/ExecuteInfo.txt`` and then falls
    back to ``C:/Program Files (x86)``. Neither works when the Documents folder is
    redirected (OneDrive) and the game lives on another drive, which is exactly
    the setup this was first run on -- the library then exits before a game can
    start. The uninstall key is written by the Battle.net installer regardless.
    """
    if sys.platform != "win32":
        return None
    import winreg

    key_path = r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\StarCraft II"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
            location, _ = winreg.QueryValueEx(key, "InstallLocation")
    except OSError:
        return None
    return location if location and (Path(location) / "Versions").is_dir() else None


def ensure_sc2_path() -> None:
    """Point python-sc2 at the game before it resolves its paths.

    An explicit ``SC2PATH`` always wins. Must run before the first access to
    ``sc2.paths.Paths``, which resolves lazily and exits the process on failure.
    """
    if os.environ.get("SC2PATH"):
        return
    found = windows_sc2_install()
    if found:
        os.environ["SC2PATH"] = found


def installed_locale(install: Path) -> str | None:
    """The language the game is installed in, such as ``zhTW``; None if unclear."""
    try:
        text = (install / ".build.info").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found = set(re.findall(r"\b([a-z]{2}[A-Z]{2}) text\b", text))
    return found.pop() if len(found) == 1 else None


def use_installed_locale() -> None:
    """Start the game in the language it is installed in.

    Started through the API it takes English, and where only another language is
    installed it first downloads some 600 MB of it, at a few KB/s, behind a
    window that python-sc2 closes again after three minutes.
    """
    from sc2.sc2process import SC2Process

    locale = installed_locale(Path(os.environ.get("SC2PATH", "")))
    if locale is None:
        return
    launch = SC2Process._launch

    def launch_in_that_language(self):
        self._arguments.update({"-localeiddata": locale, "-localeidassets": locale})
        return launch(self)

    SC2Process._launch = launch_in_that_language


PLAYER_SETTINGS = frozenset(
    """
    hotkeyprofile ignorehotkeyconflicts enablefunctionkeys quickcastmode controlgroupmode
    mousescrollenabled mousewheelzoomenabled mouseoverridesensitivityenabled dragscrollinverted
    camerafollow camerasmartpan selectallconjoined selectuncontrolable winkeydisabled
    systemutilitykeysdisabled swapctrlcmd
    colorblind teamcoloredlifestatus unitcolorstyle additionalteamcolor
    overridecolorally overridecolorhostile overridecolorneutral overridecolorself overridecolorselfminimap
    overridecolorblindally overridecolorblindhostile overridecolorblindneutral overridecolorblindself
    overridecolorblindselfminimap
    gametooltips showalerts buildgridhint showcurrentordermodel showunitpoints showworkerstatus
    simplecommandcard displayunitstatus displayflyerhelper tickedunitstatus subtitles
    sound soundeffects soundambience soundherds soundresponses soundvoices soundui soundglobal
    soundmovement sounderrors music musiccontinuous alternateclock alertfadesound
    soundeffectsvolume soundambiencevolume sounduivolume soundvoicesvolume
    """.split()
)
"""The settings the game keeps per account, minus the social and campaign ones.
Everything else (graphics, mouse speed, main and music volume) is kept per
computer, and the game reads that by itself."""


def player_settings_dir() -> Path | None:
    """Where StarCraft II keeps this player's settings, or None."""
    if sys.platform == "win32":
        import ctypes

        # Asked of Windows, because OneDrive moves Documents elsewhere.
        buffer = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buffer) != 0:
            return None
        candidates = [Path(buffer.value) / "StarCraft II"]
    elif sys.platform == "darwin":
        candidates = [Path.home() / "Library/Application Support/Blizzard/StarCraft II"]
    elif os.environ.get("WINEPREFIX"):
        users = Path(os.environ["WINEPREFIX"]) / "drive_c" / "users"
        candidates = sorted(users.glob("*/*Documents/StarCraft II"))
    else:
        return None
    return next((path for path in candidates if path.is_dir()), None)


def _read_variables(path: Path) -> dict[str, tuple[str, str]]:
    """``{lower-case name: (name as written, value)}``. The game may care about
    the spelling of a name, so it is handed back the way the game wrote it."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    pairs = [line.split("=", 1) for line in lines if "=" in line]
    return {n.strip().lower(): (n.strip(), v.strip()) for n, v in pairs}


def _tell(message: str) -> None:
    """Print, whatever the console can show: a file name must not stop a game."""
    encoding = sys.stdout.encoding or "utf-8"
    print(message.encode(encoding, "replace").decode(encoding), flush=True)


def _newest(paths) -> Path | None:
    return max(paths, key=lambda path: path.stat().st_mtime, default=None)


def _copy_newer(source: Path, target: Path) -> None:
    """Copy unless ``target`` is as new. Never leaves half a file behind: it
    would look newer than the good one and stay for ever."""
    if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
        return
    target.parent.mkdir(exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        # Not the permissions: a read-only copy could not be replaced later.
        shutil.copyfile(source, part)
        times = source.stat()
        os.utime(part, ns=(times.st_atime_ns, times.st_mtime_ns))
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def player_settings(folder: Path) -> dict[str, str]:
    """The player's own hotkeys and options, as the game's settings.

    A game started through the API is not signed in, so it leaves out what is
    stored under ``Accounts``. Custom hotkeys are copied to the folder it does
    look in; nothing the player already has there is replaced by an older file.
    """
    account = _newest(folder.glob("Accounts/*/Variables.txt"))
    found = _read_variables(account) if account else {}
    settings = {
        name: value
        for key, (name, value) in found.items()
        if key in PLAYER_SETTINGS and value and not any(ord(c) < 32 or ord(c) == 127 for c in value)
    }

    source = account.parent if account else folder / "Accounts"
    profiles = list(source.glob("Hotkeys/*.SC2Hotkeys" if account else "*/Hotkeys/*.SC2Hotkeys"))
    for profile in profiles:
        try:
            _copy_newer(profile, folder / "Hotkeys" / profile.name)
        except OSError as exc:
            _tell(f"Could not copy the hotkeys {profile.name}: {exc}")

    shared = folder / "Variables.txt"
    try:
        chosen = shared.is_file() and "hotkeyprofile" in _read_variables(shared)
    except OSError:
        chosen = True  # cannot tell, so leave the hotkeys as the game has them
    if account is None and profiles and not chosen:
        # Nothing says which one is in use: the one edited last.
        settings["hotkeyprofile"] = _newest(profiles).stem
    return settings


def list_replay_in_game(replay: Path, folder: Path | None) -> list[Path]:
    """Copy a replay to where the signed-in game looks for its replay list.

    A game started through the API is not signed in and keeps its own replays
    outside ``Accounts``, where the list does not show them.
    """
    if folder is None or not replay.is_file():
        return []
    # An account without settings of its own has no Variables.txt.
    account = _newest(folder.glob("Accounts/*/Variables.txt"))
    characters = account.parent.glob("*-S2-*") if account else folder.glob("Accounts/*/*-S2-*")
    copies = []
    for character in characters:
        target = character / "Replays" / "Multiplayer" / replay.name
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            _copy_newer(replay, target)
        except OSError as exc:
            _tell(f"Could not add the replay to the game's list: {exc}")
        else:
            copies.append(target)
    return copies


def carry_player_settings() -> None:
    """Start the human's game, the full-screen one, with the player's settings."""
    from sc2.sc2process import SC2Process

    folder = player_settings_dir()
    try:
        settings = player_settings(folder) if folder else {}
    except OSError as exc:
        _tell(f"Could not read your StarCraft II settings ({exc}); using the game's own.")
        return
    if not settings:
        return
    hotkeys = next((v for n, v in settings.items() if n.lower() == "hotkeyprofile"), "unchanged")
    _tell(f"Using {len(settings)} of your StarCraft II settings; hotkeys: {hotkeys}")
    launch = SC2Process._launch

    def launch_with_settings(self):
        if self._arguments.get("-displayMode") == "1":
            self._arguments.update({f"-{name}": value for name, value in settings.items()})
        return launch(self)

    SC2Process._launch = launch_with_settings


def _resolve_map(name: str):
    """A project-local map if there is one, else the game's own Maps folder."""
    from sc2 import maps

    local = find_project_map(name)
    if local is not None:
        return maps.Map(local)
    try:
        return maps.get(name)
    except (KeyError, FileNotFoundError) as exc:
        raise SystemExit(
            f"Map '{name}' not found in {PROJECT_MAPS} or in the game's Maps folder. "
            f"Put {name}.SC2Map under {PROJECT_MAPS} and try again."
        ) from exc


def ladder_portconfig(start_port: int):
    """The ports both bots must send when joining, derived from ``--StartPort``.

    Every participant has to send the identical set or the join fails. The layout
    is the convention of the python-sc2 ladder launcher that AI Arena bots have
    used since Sc2LadderServer: ``start + 1`` is the unused legacy shared port,
    ``start + 2, + 3`` the host pair and ``start + 4, + 5`` the guest pair.
    Passing both pairs explicitly also keeps ``Portconfig`` from picking random
    free ports of its own.
    """
    from sc2.portconfig import Portconfig

    ports = [start_port + offset for offset in range(1, 6)]
    config = Portconfig(server_ports=[ports[1], ports[2]], player_ports=[[ports[3], ports[4]]])
    config.shared = ports[0]
    return config


def _run_ladder(
    game_port: int,
    start_port: int,
    ladder_server: str | None = None,
    opponent_id: str | None = None,
    realtime: bool = False,
) -> None:
    """Join the match the ladder has already created.

    The ladder starts StarCraft II and creates the game itself; the bot only
    connects to the websocket at ``--GamePort`` and joins. python-sc2 ships no
    launcher for that (``run_ladder_game`` lives in bot templates, not in the
    library), so this calls ``play_from_websocket`` directly.
    """
    import asyncio

    from sc2.data import Race
    from sc2.main import play_from_websocket
    from sc2.player import Bot

    from bot.hybrid_bot import TerranHybridBot

    ai = TerranHybridBot()
    ai.opponent_id = opponent_id
    host = ladder_server or "127.0.0.1"
    result = asyncio.run(
        play_from_websocket(
            f"ws://{host}:{game_port}/sc2api",
            Bot(Race.Terran, ai),
            realtime,
            ladder_portconfig(start_port),
        )
    )
    print(f"Result: {result}")


def lift_ws_message_limit() -> None:
    """Let the client hand back replays larger than aiohttp's 4 MiB default.

    python-sc2 opens its websocket with aiohttp's default ``max_msg_size`` and
    offers no way to change it. A long game with many orders produces a replay
    above that size; the save then fails after the game has already been played
    and the replay is lost. Local play only -- the ladder saves replays itself.
    """
    import aiohttp

    original = aiohttp.ClientSession.ws_connect
    if getattr(original, "_no_msg_limit", False):
        return

    def ws_connect(self, url, **kwargs):
        kwargs.setdefault("max_msg_size", 0)  # 0 disables the limit
        return original(self, url, **kwargs)

    ws_connect._no_msg_limit = True
    aiohttp.ClientSession.ws_connect = ws_connect


def _run_local(
    map_name: str,
    difficulty: str,
    realtime: bool,
    opponent_race: str,
    *,
    replay: str | None = None,
    versus_human: bool = False,
    watch: bool = False,
) -> None:
    """Play locally: against the built-in AI, or against you.

    ``versus_human`` needs a client with a window, i.e. the retail Windows or Mac
    build. The headless Linux packages have no renderer, so there is nothing for a
    human to look at -- use ``--replay`` with those and watch the result in the
    retail client afterwards.
    """
    ensure_sc2_path()
    use_installed_locale()
    lift_ws_message_limit()

    from sc2.data import AIBuild, Difficulty, Race
    from sc2.main import run_game
    from sc2.player import Bot, Computer, Human

    from bot.hybrid_bot import TerranHybridBot

    if replay:
        # The client writes the replay itself and does not create directories.
        replay = str(Path(replay).resolve())
        Path(replay).parent.mkdir(parents=True, exist_ok=True)

    if watch:
        from sc2.sc2process import SC2Process

        orig_launch = SC2Process._launch

        def _fullscreen_launch(self):
            self._arguments["-displayMode"] = "1"
            return orig_launch(self)

        SC2Process._launch = _fullscreen_launch
        os.environ.setdefault("SHOW_WINRATE_CHAT", "5")
        realtime = True

    bot = Bot(Race.Terran, TerranHybridBot(surrenders=versus_human or watch))
    if versus_human:
        # Human first so the window follows your player slot. Full screen because
        # a window's top and bottom edges end up off the screen or behind the
        # taskbar, and the camera only scrolls when the mouse reaches them.
        players = [Human(Race[opponent_race], fullscreen=True), bot]
        realtime = True  # a human cannot play faster than real time
    else:
        build = AIBuild.RandomBuild if watch else AIBuild.Macro
        players = [
            bot,
            Computer(Race[opponent_race], Difficulty[difficulty], ai_build=build),
        ]

    try:
        result = run_game(
            _resolve_map(map_name),
            players,
            realtime=realtime,
            # Keep fog of war enabled: all 5 ONNX models & rush alerts expect
            # legitimate fog-of-war enemy counts; disable_fog=True feeds OOD
            # full-map army totals and ruins spectator win rate.
            disable_fog=False,
            save_replay_as=replay,
        )
    finally:
        # Also when the two games close at different moments, which is an error
        # after the replay has been written.
        if replay and versus_human and list_replay_in_game(Path(replay), player_settings_dir()):
            _tell("The replay is also in the game's own list, under your account.")
    print(f"Result: {result}")
    if replay:
        print(f"Replay: {replay}")
        print("Open it in the retail StarCraft II client to watch the bot play.")


NET_PORT = 14380
"""The one TCP port the host opens for a game across two computers."""

NET_GAME_PORT = 14381
"""First of the four ports the game itself uses, on each computer's loopback only."""

NET_PROTOCOL = 1
"""Raised when the relay below changes in a way older copies of this file cannot follow."""


def net_portconfig(base_port: int):
    """The ports both sides put in their join request: ``base`` .. ``base + 3``."""
    from sc2.portconfig import Portconfig

    return Portconfig(
        server_ports=[base_port, base_port + 1],
        player_ports=[[base_port + 2, base_port + 3]],
    )


def detect_lan_ip() -> str | None:
    """This machine's address on its default route, or None when it has none.

    Connecting a UDP socket sends nothing; it only makes the OS pick the
    interface it would use. On a VPN or with several adapters the answer may be
    the wrong one, which is why ``--host-ip`` can override it.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # TEST-NET-1, never routed
            return probe.getsockname()[0]
    except OSError:
        return None


# --------------------------------------------------------------------------
# Relay between the two computers.
#
# The game cannot be pointed at another computer: the joining client binds its
# own sockets to the ``host_ip`` of the join request, an address only the host
# has, and then waits forever without an error. So both games are left on
# loopback, where each believes the other one is local, and this carries the
# traffic: UDP between the two game ports, plus the TCP connection the joining
# client opens to the creator. Everything runs over connections the guest opens
# to one port on the host, so only the host has to be reachable.
#
# Plain threads rather than asyncio: python-sc2 occupies the event loop with the
# bot's own computations, and those must not delay the game's packets.
# --------------------------------------------------------------------------


class NetLinkError(Exception):
    """The two computers cannot play together; the message says why."""


def _send_message(sock, message: dict) -> None:
    sock.sendall(json.dumps(message).encode() + b"\n")


def _read_message(sock) -> dict:
    """One JSON line. Read bytewise, because raw game traffic follows it."""
    line = b""
    while not line.endswith(b"\n"):
        byte = sock.recv(1)
        if not byte or len(line) >= 1024:
            raise ValueError("not a run.py link")
        line += byte
    message = json.loads(line)
    if not isinstance(message, dict):
        raise ValueError("not a run.py link")
    return message


def _read_exactly(sock, count: int) -> bytes:
    data = b""
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        if not chunk:
            raise EOFError
        data += chunk
    return data


def _start_thread(target, *args) -> None:
    threading.Thread(target=target, args=args, daemon=True).start()


def _open_for_traffic(sock) -> None:
    """After the handshake: no timeout, no batching, and notice a dead peer."""
    sock.settimeout(None)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)


def _carry_datagrams(link, udp, game_port: int) -> None:
    """Exchange UDP packets with the local game over ``link`` until it closes."""
    done = threading.Event()
    udp.settimeout(0.5)

    def outgoing():
        while not done.is_set():
            try:
                data = udp.recv(65535)
            except (TimeoutError, ConnectionResetError):
                continue  # Windows reports an unreachable peer on the next receive
            except OSError:
                return
            try:
                link.sendall(struct.pack("!H", len(data)) + data)
            except OSError:
                return

    _start_thread(outgoing)
    try:
        while True:
            (size,) = struct.unpack("!H", _read_exactly(link, 2))
            udp.sendto(_read_exactly(link, size), ("127.0.0.1", game_port))
    except (EOFError, OSError):
        pass
    finally:
        done.set()
        udp.close()
        link.close()


def _carry_stream(a, b) -> None:
    """Copy bytes both ways between two TCP connections until both directions end."""

    def pump(source, target):
        try:
            while data := source.recv(65536):
                target.sendall(data)
        except OSError:
            pass
        try:
            target.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    other = threading.Thread(target=pump, args=(b, a), daemon=True)
    other.start()
    pump(a, b)
    other.join()
    a.close()
    b.close()


def _stop_listening(listener) -> None:
    """Close a listening socket another thread is blocked on in ``accept``.

    On Linux ``close`` alone leaves the port open until that call returns;
    ``shutdown`` wakes it. Windows refuses the ``shutdown`` but needs no help.
    """
    try:
        listener.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    listener.close()


def _local_udp(port: int):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        sock.close()
        raise
    return sock


class HostRelay:
    """The host's end: stands in for the guest's game on this computer.

    ``identity`` is what both sides must agree on, see :func:`_net_identity`.
    One guest at a time; after one leaves or is turned away the next may connect.
    """

    def __init__(self, port: int, game_port: int, identity: dict, address: str = "0.0.0.0"):
        self._game_port = game_port
        self._identity = identity
        self._token = None
        self._lock = threading.Lock()
        self._listener = socket.create_server((address, port))
        self.port = self._listener.getsockname()[1]
        _start_thread(self._accept)

    def close(self) -> None:
        _stop_listening(self._listener)

    def _accept(self) -> None:
        while True:
            try:
                link, _ = self._listener.accept()
            except OSError:
                return  # closed
            _start_thread(self._serve, link)

    def _serve(self, link) -> None:
        try:
            link.settimeout(10)
            hello = _read_message(link)
            if hello.get("kind") == "stream":
                self._serve_stream(link, hello)
            else:
                self._serve_game(link, hello)
        except (OSError, ValueError):
            pass  # not our guest, or it left
        finally:
            link.close()

    def _serve_game(self, link, hello: dict) -> None:
        for key, wanted in self._identity.items():
            if hello.get(key) != wanted:
                _send_message(link, {"refused": key, "host": wanted})
                print(f"Turned a guest away: their {key} is {hello.get(key)!r}, not {wanted!r}.", flush=True)
                return
        token = secrets.token_hex(16)
        with self._lock:
            busy = self._token is not None
            if not busy:
                self._token = token
        if busy:
            _send_message(link, {"refused": "busy"})
            return
        try:
            with _local_udp(self._game_port + 2) as udp:
                _send_message(link, {"token": token})
                print("Your friend is connected; the game starts when theirs has loaded.", flush=True)
                _open_for_traffic(link)
                _carry_datagrams(link, udp, self._game_port)
        finally:
            self._token = None

    def _serve_stream(self, link, hello: dict) -> None:
        if self._token is None or hello.get("token") != self._token:
            return
        with socket.create_connection(("127.0.0.1", self._game_port + 1), timeout=10) as game:
            _open_for_traffic(link)
            _open_for_traffic(game)
            _carry_stream(link, game)


class GuestRelay:
    """The guest's end: stands in for the host's game on this computer."""

    def __init__(self, host: str, port: int, game_port: int, identity: dict):
        self._host = (host, port)
        try:
            udp = _local_udp(game_port)
            self._listener = socket.create_server(("127.0.0.1", game_port + 1))
        except OSError as exc:
            raise NetLinkError(
                f"Ports {game_port}-{game_port + 3} are in use on this computer ({exc}). "
                "--host-game and --join are for two computers; to play on the host's own, use --human there."
            ) from exc
        try:
            link = socket.create_connection(self._host, timeout=10)
            _send_message(link, {"kind": "game", **identity})
            answer = _read_message(link)
        except ValueError as exc:
            raise NetLinkError(f"Something other than run.py --host-game answers at {host} port {port}.") from exc
        except OSError as exc:
            raise NetLinkError(
                f"Cannot reach {host} port {port} ({exc}). Check that the host shows "
                "'Waiting for your friend', that the address is right, and that the host's "
                f"firewall lets TCP port {port} in."
            ) from exc
        if "token" not in answer:
            raise NetLinkError(_refusal(answer, identity))
        self._token = answer["token"]
        self._link = link
        _open_for_traffic(link)
        _start_thread(_carry_datagrams, link, udp, game_port + 2)
        _start_thread(self._accept)

    def close(self) -> None:
        _stop_listening(self._listener)
        try:
            self._link.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def _accept(self) -> None:
        while True:
            try:
                game, _ = self._listener.accept()
            except OSError:
                return  # closed
            _start_thread(self._forward, game)

    def _forward(self, game) -> None:
        try:
            link = socket.create_connection(self._host, timeout=10)
        except OSError:
            game.close()
            return
        _send_message(link, {"kind": "stream", "token": self._token})
        _open_for_traffic(link)
        _open_for_traffic(game)
        _carry_stream(game, link)


def _refusal(answer: dict, identity: dict) -> str:
    key = answer.get("refused")
    if key == "busy":
        return "Someone else has already joined this game."
    what = {
        "protocol": "The two copies of run.py are from different versions; copy the host's run.py again.",
        "game": "The two computers run different versions of StarCraft II; update both.",
        "map": "The two computers use different map files; copy the host's file and pass the same --map.",
    }.get(key, "The host turned this computer away.")
    return f"{what} Host: {answer.get('host')}. This computer: {identity.get(key)}."


async def _net_identity(server, shared_map: str) -> dict:
    """What host and guest must have in common, in the order it is checked."""
    ping = (await server.ping()).ping
    return {
        "protocol": NET_PROTOCOL,
        "game": f"{ping.game_version} (build {ping.base_build})",
        "map": shared_map,
    }


def report_refused_join():
    """Context manager: stop with the reason when the game refuses a join.

    python-sc2 ignores the refusal and fails later with an unrelated message.
    """
    import contextlib

    from s2clientprotocol import sc2api_pb2 as sc_pb
    from sc2.client import Client

    @contextlib.contextmanager
    def patched():
        original = Client._execute

        async def execute(self, **kwargs):
            response = await original(self, **kwargs)
            if "join_game" in kwargs and response.join_game.HasField("error"):
                reason = sc_pb.ResponseJoinGame.Error.Name(response.join_game.error)
                details = response.join_game.error_details
                raise SystemExit(f"Could not join the game: {reason} {details}".rstrip())
            return response

        Client._execute = execute
        try:
            yield
        finally:
            Client._execute = original

    return patched()


def _absolute_replay(replay: str | None) -> str | None:
    if not replay:
        return None
    # The client writes the replay itself and does not create directories.
    replay = str(Path(replay).resolve())
    Path(replay).parent.mkdir(parents=True, exist_ok=True)
    return replay


def net_map_name(map_name: str, data: bytes) -> str:
    """The name both computers give the map inside their own game client.

    Lower-cased because the two sides type ``--map`` independently. The digest is
    there because the game compares names only: two different files of one name
    would put the players on different maps without any error.
    """
    return f"{map_name.lower()}-{hashlib.sha256(data).hexdigest()[:8]}.SC2Map"


async def _hand_map_to_client(server, map_name: str) -> str:
    """Give this computer's game its own copy of the map; returns the shared name.

    A game across two computers cannot name the map by a path on the host's
    disk: the guest's client looks the same string up on its own disk. So each
    side uploads its copy of the file to its own client (which keeps it in its
    temp directory), and the game is created with a bare relative name.
    """
    from s2clientprotocol import sc2api_pb2 as sc_pb

    game_map = _resolve_map(map_name)
    data = game_map.data
    shared_name = net_map_name(map_name, data)
    response = await server._execute(
        save_map=sc_pb.RequestSaveMap(map_path=shared_name, map_data=data)
    )
    if response.save_map.HasField("error"):
        reason = sc_pb.ResponseSaveMap.Error.Name(response.save_map.error)
        raise SystemExit(f"The game refused the map file {game_map.path}: {reason}")
    return shared_name


def _finish_net_game(play, replay: str | None) -> None:
    """Run ``play()`` to its end and report it, also when the game is closed early."""
    import asyncio

    import aiohttp
    from sc2.protocol import ConnectionAlreadyClosedError

    try:
        result = asyncio.run(play())
    except NetLinkError as exc:
        raise SystemExit(str(exc)) from None
    except (KeyboardInterrupt, ConnectionAlreadyClosedError, aiohttp.ClientError, ConnectionError) as exc:
        # Ctrl+C makes python-sc2 close the game, which then surfaces as one of these.
        raise SystemExit(f"Stopped: the game was closed before it finished ({type(exc).__name__}).") from None
    print(f"Result: {result}")
    if replay and result is not None and Path(replay).is_file():
        print(f"Replay: {replay}")


def _run_net_host(
    map_name: str,
    host_ip: str | None,
    port: int,
    *,
    replay: str | None = None,
) -> None:
    """Create a game here, let the bot play it, and wait for a friend to join.

    The friend runs ``python run.py --join <this machine's address>`` on their own
    computer with their own copy of the game and of the map. Only this side
    needs the model.
    """
    ensure_sc2_path()
    use_installed_locale()
    lift_ws_message_limit()

    from sc2 import maps
    from sc2.data import CreateGameError, Race
    from sc2.main import play_from_websocket
    from sc2.player import Bot, Human
    from sc2.sc2process import SC2Process

    from bot.hybrid_bot import TerranHybridBot

    address = host_ip or detect_lan_ip()
    if not address:
        raise SystemExit("Could not work out this computer's address; pass it with --host-ip.")
    replay = _absolute_replay(replay)
    _resolve_map(map_name)  # fail on a missing map before the game is started
    bot = Bot(Race.Terran, TerranHybridBot(surrenders=True))

    async def play():
        async with SC2Process() as server:
            shared_map = await _hand_map_to_client(server, map_name)
            identity = await _net_identity(server, shared_map)
            # The guest's race is whatever they join with; Random is a placeholder.
            created = await server.create_game(
                maps.Map(Path(shared_map)), [bot, Human(Race.Random)], True
            )
            if created.create_game.HasField("error"):
                reason = CreateGameError(created.create_game.error).name
                details = created.create_game.error_details
                raise SystemExit(f"Could not create the game: {reason} {details}".rstrip())
            try:
                relay = HostRelay(port, NET_GAME_PORT, identity)
            except OSError as exc:
                raise SystemExit(f"Cannot open TCP port {port} ({exc}); pick another with --net-port.") from exc
            custom_port = "" if port == NET_PORT else f" --net-port {port}"
            print(
                f"Waiting for your friend. They run (--race is the race they play):\n"
                f"    python run.py --join {address} --map {map_name}{custom_port} --race Zerg\n"
                f"This computer's firewall must let TCP port {port} in.",
                flush=True,
            )
            try:
                with report_refused_join():
                    return await play_from_websocket(
                        server._ws, bot, True, net_portconfig(NET_GAME_PORT),
                        save_replay_as=replay, should_close=False,
                    )
            finally:
                relay.close()

    _finish_net_game(play, replay)


def _run_net_join(
    host: str,
    race: str,
    port: int,
    map_name: str,
    *,
    replay: str | None = None,
) -> None:
    """Join a game a friend is hosting, as the human player.

    Starts this computer's own StarCraft II and connects it to the host. Nothing
    from ``bot/`` is imported, so the joining side needs no model and no
    onnxruntime -- only python-sc2, this file, and the map the host is using.
    """
    ensure_sc2_path()
    use_installed_locale()
    lift_ws_message_limit()

    from sc2.data import Race
    from sc2.main import play_from_websocket
    from sc2.player import Human
    from sc2.sc2process import SC2Process

    replay = _absolute_replay(replay)
    _resolve_map(map_name)  # fail on a missing map before the game is started
    player = Human(Race[race])

    async def play():
        async with SC2Process(fullscreen=True) as server:
            shared_map = await _hand_map_to_client(server, map_name)
            identity = await _net_identity(server, shared_map)
            print(f"Connecting to {host} port {port} ...", flush=True)
            relay = GuestRelay(host, port, NET_GAME_PORT, identity)
            print("Connected; the game is loading.", flush=True)
            try:
                with report_refused_join():
                    return await play_from_websocket(
                        server._ws, player, True, net_portconfig(NET_GAME_PORT),
                        save_replay_as=replay, should_close=False,
                    )
            finally:
                relay.close()

    _finish_net_game(play, replay)


def main(argv: list[str] | None = None) -> int:
    # No abbreviations: the ladder passes options this parser does not know, and a
    # prefix of one of ours (--ho, --j) must stay unknown rather than match.
    parser = argparse.ArgumentParser(description="TerranHybrid bot launcher", allow_abbrev=False)
    parser.add_argument("--local", action="store_true", help="play the built-in AI locally")
    parser.add_argument("--map", default="AutomatonLE")
    parser.add_argument(
        "--difficulty",
        default="Hard",
        choices=["VeryEasy", "Easy", "Medium", "MediumHard", "Hard", "Harder",
                 "VeryHard", "CheatVision", "CheatMoney", "CheatInsane"],
    )
    parser.add_argument("--race", default="Zerg", choices=["Terran", "Zerg", "Protoss", "Random"])
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument(
        "--micro",
        default=None,
        choices=["rl", "scripted"],
        help="override the MICRO_MODE environment variable",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="path to a policy .onnx (default: models/policy.onnx)",
    )
    parser.add_argument(
        "--replay",
        default=None,
        metavar="PATH",
        help="save a .SC2Replay you can watch in the retail client",
    )
    parser.add_argument(
        "--human",
        action="store_true",
        help="play against the bot yourself; needs the retail (windowed) client",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="spectate the bot vs built-in AI fullscreen with fog disabled and 10s winrate chat",
    )
    net = parser.add_argument_group("two computers", "the bot plays here, a friend joins from theirs")
    net.add_argument(
        "--host-game",
        action="store_true",
        help="create a game on this computer and wait for a friend to --join it",
    )
    net.add_argument(
        "--join",
        default=None,
        metavar="HOST",
        help="join the game a friend is hosting; --race is the race you play, "
             "--map the map the host is using",
    )
    net.add_argument(
        "--host-ip",
        default=None,
        help="with --host-game: the address your friend reaches this computer at "
             "(default: the address of the default network adapter); only used in the "
             "command printed for them",
    )
    net.add_argument(
        "--net-port",
        type=int,
        default=None,
        help=f"TCP port the host opens, the same on both computers (default {NET_PORT})",
    )
    ladder = parser.add_argument_group("ladder", "supplied by the AI Arena match runner")
    ladder.add_argument("--GamePort", type=int, default=None)
    ladder.add_argument("--StartPort", type=int, default=None)
    ladder.add_argument("--LadderServer", default=None)
    ladder.add_argument("--OpponentId", default=None)
    ladder.add_argument("--RealTime", action="store_true")
    # The ladder may pass options this bot has no use for (--ComputerOpponent and
    # friends), and an argument error there forfeits the match. A typo in a local
    # run should still be reported, so only the ladder path tolerates extras.
    args, extras = parser.parse_known_args(argv)
    local = args.local or args.human or args.watch
    ladder_match = not local and args.GamePort is not None and args.StartPort is not None
    networked = not ladder_match and (args.host_game or args.join is not None)
    net_port = NET_PORT if args.net_port is None else args.net_port
    if not ladder_match:
        if (local or networked) and extras:
            parser.error(f"unrecognized arguments: {' '.join(extras)}")
        if args.host_game and args.join is not None:
            parser.error("--host-game and --join are the two sides of one game; pick one")
        if networked and local:
            parser.error("--host-game/--join cannot be combined with --local or --human")
        if not networked and (args.host_ip is not None or args.net_port is not None):
            parser.error("--host-ip and --net-port only apply to --host-game and --join")
        if args.host_ip is not None and not args.host_game:
            parser.error("--host-ip only applies to --host-game; --join takes the address itself")
        if "" in (args.join, args.host_ip):
            parser.error("--join and --host-ip need an address such as 192.168.1.23")
        if not 1024 <= net_port <= 65535 or 0 <= net_port - NET_GAME_PORT <= 3:
            parser.error(
                f"--net-port must be between 1024 and 65535 and not {NET_GAME_PORT}-{NET_GAME_PORT + 3}, "
                "which the game itself uses"
            )
        if not (local or networked):
            parser.error(
                "no --local or --human, and the ladder's --GamePort/--StartPort are missing; "
                "for a game on this machine use: python run.py --local"
            )

    if args.micro:
        os.environ["MICRO_MODE"] = args.micro
    if args.model:
        os.environ["MICRO_MODEL_PATH"] = args.model

    if networked and args.host_game:
        _run_net_host(args.map, args.host_ip, net_port, replay=args.replay)
    elif networked:
        carry_player_settings()
        _run_net_join(args.join, args.race, net_port, args.map, replay=args.replay)
    elif local:
        if args.human:
            carry_player_settings()
        _run_local(
            args.map,
            args.difficulty,
            args.realtime,
            args.race,
            replay=args.replay,
            versus_human=args.human,
            watch=args.watch,
        )
    else:
        _run_ladder(
            args.GamePort,
            args.StartPort,
            args.LadderServer,
            args.OpponentId,
            args.RealTime,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
