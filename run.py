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


def _run_ladder() -> None:
    """Play a ladder match, using the connection details the ladder supplies."""
    from sc2.data import Race
    from sc2.main import run_ladder_game
    from sc2.player import Bot

    from bot.hybrid_bot import TerranHybridBot

    run_ladder_game(Bot(Race.Terran, TerranHybridBot()))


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
    from sc2 import maps
    from sc2.data import AIBuild, Difficulty, Race
    from sc2.main import run_game
    from sc2.player import Bot, Computer, Human

    from bot.hybrid_bot import TerranHybridBot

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
        maps.get(map_name),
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
