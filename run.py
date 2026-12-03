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


def _run_ladder() -> None:
    """Play a ladder match, using the connection details the ladder supplies."""
    from sc2.data import Race
    from sc2.main import run_ladder_game
    from sc2.player import Bot

    from bot.hybrid_bot import TerranHybridBot

    run_ladder_game(Bot(Race.Terran, TerranHybridBot()))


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
    args = parser.parse_args(argv)

    if args.micro:
        os.environ["MICRO_MODE"] = args.micro
    if args.model:
        os.environ["MICRO_MODEL_PATH"] = args.model

    if args.local or args.human:
        _run_local(
            args.map,
            args.difficulty,
            args.realtime,
            args.race,
            replay=args.replay,
            versus_human=args.human,
        )
    else:
        _run_ladder()
    return 0


if __name__ == "__main__":
    sys.exit(main())
