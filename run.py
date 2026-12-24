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
import os
import sys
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
) -> None:
    """Play locally: against the built-in AI, or against you.

    ``versus_human`` needs a client with a window, i.e. the retail Windows or Mac
    build. The headless Linux packages have no renderer, so there is nothing for a
    human to look at -- use ``--replay`` with those and watch the result in the
    retail client afterwards.
    """
    ensure_sc2_path()
    lift_ws_message_limit()

    from sc2.data import AIBuild, Difficulty, Race
    from sc2.main import run_game
    from sc2.player import Bot, Computer, Human

    from bot.hybrid_bot import TerranHybridBot

    if replay:
        # The client writes the replay itself and does not create directories.
        replay = str(Path(replay).resolve())
        Path(replay).parent.mkdir(parents=True, exist_ok=True)

    bot = Bot(Race.Terran, TerranHybridBot())
    if versus_human:
        # Human first so the window follows your player slot.
        players = [Human(Race[opponent_race]), bot]
        realtime = True  # a human cannot play faster than real time
    else:
        players = [
            bot,
            Computer(Race[opponent_race], Difficulty[difficulty], ai_build=AIBuild.Macro),
        ]

    result = run_game(
        _resolve_map(map_name),
        players,
        realtime=realtime,
        save_replay_as=replay,
    )
    print(f"Result: {result}")
    if replay:
        print(f"Replay: {replay}")
        print("Open it in the retail StarCraft II client to watch the bot play.")


NET_BASE_PORT = 14380
"""First of the four consecutive ports a game across two computers uses."""


def net_portconfig(base_port: int):
    """The ports of a game across two computers: ``base`` .. ``base + 3``.

    Host and guest have to send the identical set, so it is derived from one
    number both sides can agree on instead of being picked at random.
    """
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
    import socket

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # TEST-NET-1, never routed
            return probe.getsockname()[0]
    except OSError:
        return None


def join_through_host(host_ip: str):
    """Context manager: make this process's join request name the host's address.

    StarCraft II connects the two game clients to each other itself; the join
    request only has to say where the creator of the game is (``host_ip``, which
    defaults to localhost). python-sc2's ``Client.join_game`` has no parameter
    for that field, so it is filled in on the way out.
    """
    import contextlib

    from sc2.client import Client

    @contextlib.contextmanager
    def patched():
        original = Client._execute

        async def execute(self, **kwargs):
            request = kwargs.get("join_game")
            if request is not None:
                request.host_ip = host_ip
            return await original(self, **kwargs)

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


def _run_net_host(
    map_name: str,
    host_ip: str | None,
    base_port: int,
    *,
    replay: str | None = None,
) -> None:
    """Create a game here, let the bot play it, and wait for a friend to join.

    The friend runs ``python run.py --join <this machine's address>`` on their own
    computer with their own copy of the game. Only this side needs the model.
    """
    import asyncio

    ensure_sc2_path()
    lift_ws_message_limit()

    from sc2.data import CreateGameError, Race
    from sc2.main import play_from_websocket
    from sc2.player import Bot, Human
    from sc2.sc2process import SC2Process

    from bot.hybrid_bot import TerranHybridBot

    address = host_ip or detect_lan_ip()
    if not address:
        raise SystemExit("Could not work out this computer's address; pass it with --host-ip.")
    replay = _absolute_replay(replay)
    game_map = _resolve_map(map_name)
    bot = Bot(Race.Terran, TerranHybridBot())

    async def play():
        async with SC2Process() as server:
            await server.ping()
            # The guest's race is whatever they join with; Random is a placeholder.
            created = await server.create_game(game_map, [bot, Human(Race.Random)], True)
            if created.create_game.HasField("error"):
                reason = CreateGameError(created.create_game.error).name
                details = created.create_game.error_details
                raise SystemExit(f"Could not create the game: {reason} {details}".rstrip())
            print(
                f"Waiting for your friend. They run:\n"
                f"    python run.py --join {address} --net-port {base_port} --race Zerg\n"
                f"Ports {base_port}-{base_port + 3} (TCP and UDP) must be reachable on both computers.",
                flush=True,
            )
            with join_through_host(address):
                return await play_from_websocket(
                    server._ws, bot, True, net_portconfig(base_port),
                    save_replay_as=replay, should_close=False,
                )

    result = asyncio.run(play())
    print(f"Result: {result}")
    if replay:
        print(f"Replay: {replay}")


def _run_net_join(
    host_ip: str,
    race: str,
    base_port: int,
    *,
    replay: str | None = None,
) -> None:
    """Join a game a friend is hosting, as the human player.

    Starts this computer's own StarCraft II and connects it to the host. Nothing
    from ``bot/`` is imported, so the joining side needs no model and no
    onnxruntime -- only python-sc2 and this file.
    """
    import asyncio

    ensure_sc2_path()
    lift_ws_message_limit()

    from sc2.data import Race
    from sc2.main import play_from_websocket
    from sc2.player import Human
    from sc2.sc2process import SC2Process

    replay = _absolute_replay(replay)
    player = Human(Race[race])

    async def play():
        async with SC2Process() as server:
            await server.ping()
            print(f"Joining the game at {host_ip} (ports {base_port}-{base_port + 3}) ...", flush=True)
            with join_through_host(host_ip):
                return await play_from_websocket(
                    server._ws, player, True, net_portconfig(base_port),
                    save_replay_as=replay, should_close=False,
                )

    result = asyncio.run(play())
    print(f"Result: {result}")
    if replay:
        print(f"Replay: {replay}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TerranHybrid bot launcher")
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
    net = parser.add_argument_group("two computers", "the bot plays here, a friend joins from theirs")
    net.add_argument(
        "--host-game",
        action="store_true",
        help="create a game on this computer and wait for a friend to --join it",
    )
    net.add_argument(
        "--join",
        default=None,
        metavar="HOST_IP",
        help="join the game a friend is hosting; --race is the race you play",
    )
    net.add_argument(
        "--host-ip",
        default=None,
        help="with --host-game: the address your friend reaches this computer at "
             "(default: the address of the default network adapter)",
    )
    net.add_argument(
        "--net-port",
        type=int,
        default=NET_BASE_PORT,
        help=f"first of four consecutive ports, the same on both computers (default {NET_BASE_PORT})",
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
    local = args.local or args.human
    networked = args.host_game or args.join is not None
    if (local or networked) and extras:
        parser.error(f"unrecognized arguments: {' '.join(extras)}")
    if args.host_game and args.join is not None:
        parser.error("--host-game and --join are the two sides of one game; pick one")
    if networked and local:
        parser.error("--host-game/--join cannot be combined with --local or --human")
    if not (local or networked) and (args.GamePort is None or args.StartPort is None):
        parser.error(
            "no --local or --human, and the ladder's --GamePort/--StartPort are missing; "
            "for a game on this machine use: python run.py --local"
        )

    if args.micro:
        os.environ["MICRO_MODE"] = args.micro
    if args.model:
        os.environ["MICRO_MODEL_PATH"] = args.model

    if args.host_game:
        _run_net_host(args.map, args.host_ip, args.net_port, replay=args.replay)
    elif args.join is not None:
        _run_net_join(args.join, args.race, args.net_port, replay=args.replay)
    elif local:
        _run_local(
            args.map,
            args.difficulty,
            args.realtime,
            args.race,
            replay=args.replay,
            versus_human=args.human,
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
