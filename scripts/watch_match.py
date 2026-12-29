"""Run a fast local match (current bot vs Cheat AI or an older git revision) and
open the saved .SC2Replay directly in SC2's 3rd-person Esports Observer HUD
(APM/EPM 'M', Production 'D', Units 'U', Income 'I', Army 'A').

Why replay-based Observer HUD?
------------------------------
Blizzard's SC2 Client API refuses a 3rd live Observer connection in 1v1 bot
matches ("Only 1v1 is supported when using multiple agents"). Running the match
at full speed (~1-2 min) on the retail Windows client and opening the resulting
native .SC2Replay gives the full esports observer HUD plus 10s WinRate(ONNX)
chat messages.

Examples:
    .venv-win/Scripts/python.exe scripts/watch_match.py --vs-ref aee2ab5 --map AutomatonLE
    .venv-win/Scripts/python.exe scripts/watch_match.py --difficulty CheatInsane --race Zerg
"""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _patch_small_window() -> None:
    from sc2.sc2process import SC2Process

    orig = SC2Process._launch

    def _small(self):
        self._arguments["-displayMode"] = "0"
        self._arguments["-windowwidth"] = "640"
        self._arguments["-windowheight"] = "480"
        return orig(self)

    SC2Process._launch = _small


def _guest_script(ref_dir: Path, port_json: str, name: str) -> str:
    return f"""
import asyncio, os, sys
sys.path.insert(0, {str(ref_dir)!r})
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from run import ensure_sc2_path, use_installed_locale
ensure_sc2_path()
use_installed_locale()
from sc2.data import Race
from sc2.main import play_from_websocket
from sc2.player import Bot
from sc2.portconfig import Portconfig
from sc2.sc2process import SC2Process
from bot.hybrid_bot import TerranHybridBot

_orig = SC2Process._launch
def _small(self):
    self._arguments["-displayMode"] = "0"
    self._arguments["-windowwidth"] = "640"
    self._arguments["-windowheight"] = "480"
    return _orig(self)
SC2Process._launch = _small

async def main():
    pc = Portconfig.from_json({port_json!r})
    bot = Bot(Race.Terran, TerranHybridBot(surrenders=True), name={name!r})
    async with SC2Process(fullscreen=False) as server:
        res = await play_from_websocket(server._ws, bot, False, pc, should_close=False)
        print("GUEST_RESULT:", res, flush=True)

asyncio.run(main())
"""


async def _run_vs_ref(map_path: Path, ref: str, replay_out: Path, base_port: int) -> None:
    from s2clientprotocol import sc2api_pb2 as sc_pb
    from sc2.data import Race
    from sc2.main import play_from_websocket
    from sc2.maps import Map
    from sc2.player import Bot
    from sc2.sc2process import SC2Process
    from run import net_portconfig
    from bot.hybrid_bot import TerranHybridBot

    with tempfile.TemporaryDirectory(prefix="sc2_watch_") as tmp:
        tmp_path = Path(tmp)
        ref_zip = tmp_path / "ref.zip"
        ref_dir = tmp_path / "ref_bot"
        subprocess.run(
            ["git", "-C", str(REPO), "archive", "--format=zip", "--output", str(ref_zip), ref],
            check=True,
        )
        with zipfile.ZipFile(ref_zip) as zf:
            zf.extractall(ref_dir)

        pc = net_portconfig(base_port)
        game_map = Map(map_path)
        bot_current = Bot(Race.Terran, TerranHybridBot(surrenders=True), name="current")
        guest_code = _guest_script(ref_dir, pc.as_json, ref)
        guest_py = tmp_path / "guest.py"
        guest_py.write_text(guest_code, encoding="utf-8")

        async with SC2Process(fullscreen=False) as host_server:
            req = sc_pb.RequestCreateGame(
                local_map=sc_pb.LocalMap(map_path=str(game_map.path), map_data=game_map.data),
                player_setup=[
                    sc_pb.PlayerSetup(type=sc_pb.Participant, race=Race.Terran.value, player_name="current"),
                    sc_pb.PlayerSetup(type=sc_pb.Participant, race=Race.Terran.value, player_name=ref),
                ],
                realtime=False,
                disable_fog=False,
            )
            res = await host_server._execute(create_game=req)
            if res.create_game.HasField("error"):
                raise RuntimeError(f"CreateGame failed: {res.create_game.error} {res.create_game.error_details}")
            guest = subprocess.Popen([sys.executable, "-u", str(guest_py)])
            try:
                result = await play_from_websocket(
                    host_server._ws,
                    bot_current,
                    False,
                    pc,
                    save_replay_as=str(replay_out),
                    should_close=False,
                )
                print("HOST_RESULT:", result, flush=True)
            finally:
                try:
                    guest.wait(timeout=30)
                except Exception:
                    guest.kill()


def _run_vs_ai(map_path: Path, race_name: str, difficulty_name: str, replay_out: Path) -> None:
    from sc2.data import Difficulty, Race
    from sc2.main import run_game
    from sc2.maps import Map
    from sc2.player import Bot, Computer
    from bot.hybrid_bot import TerranHybridBot

    result = run_game(
        Map(map_path),
        [
            Bot(Race.Terran, TerranHybridBot(surrenders=True), name="current"),
            Computer(Race[race_name], Difficulty[difficulty_name]),
        ],
        realtime=False,
        save_replay_as=str(replay_out),
    )
    print("AI_MATCH_RESULT:", result, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fast match & open replay in Observer HUD")
    parser.add_argument("--map", default="AutomatonLE")
    parser.add_argument("--vs-ref", default=None, help="Git ref/tag/commit for opponent bot (e.g. aee2ab5)")
    parser.add_argument("--race", default="Protoss", choices=("Terran", "Protoss", "Zerg", "Random"))
    parser.add_argument("--difficulty", default="CheatInsane")
    parser.add_argument("--winrate-every", type=float, default=10.0)
    parser.add_argument("--port", type=int, default=5680)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(REPO))
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["SHOW_WINRATE_CHAT"] = str(args.winrate_every)

    from run import ensure_sc2_path, find_project_map, use_installed_locale

    ensure_sc2_path()
    use_installed_locale()
    _patch_small_window()

    map_path = find_project_map(args.map)
    if map_path is None:
        raise SystemExit(f"Map {args.map!r} not found under {REPO / 'maps'}")

    label = f"vs_{args.vs_ref}" if args.vs_ref else f"vs_{args.difficulty}_{args.race}"
    replay_out = REPO / "replays" / f"watch_{label}_{args.map}.SC2Replay"
    replay_out.parent.mkdir(parents=True, exist_ok=True)

    if args.vs_ref:
        asyncio.run(_run_vs_ref(map_path, args.vs_ref, replay_out, args.port))
    else:
        _run_vs_ai(map_path, args.race, args.difficulty, replay_out)

    if replay_out.exists():
        print("REPLAY_SAVED:", replay_out, flush=True)
        if not args.no_open and sys.platform == "win32":
            os.startfile(str(replay_out))


if __name__ == "__main__":
    main()
