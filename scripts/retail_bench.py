"""Windows Retail 5.0.16 multi-instance training & throughput benchmark.

Launches StarCraft II retail (5.0.16) with minimal 320x240 tiled windows,
disabled audio, single-threaded BLAS/ONNX, and early training surrender to
measure maximum stable concurrency and games/hour throughput on Windows.

Example:
    .venv-win\\Scripts\\python.exe scripts\\retail_bench.py --jobs 4 --games 4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_SC2PATH = r"D:\ProgramData\StarCraft II"
DEFAULT_MAPS = ("AutomatonLE", "KairosJunctionLE", "BlueshiftLE")
DEFAULT_RACES = ("Terran", "Protoss", "Zerg")


def _find_map(name: str) -> Path:
    maps_dir = ROOT / "maps"
    for p in maps_dir.rglob(f"{name}.SC2Map"):
        return p
    raise FileNotFoundError(f"Map {name}.SC2Map not found under {maps_dir}")


def _patch_sc2_minimal_window(slot: int, width: int, height: int) -> None:
    """Force minimal tiled window + no audio for retail SC2 training."""
    from sc2 import sc2process

    orig_init = sc2process.SC2Process.__init__
    col = slot % 3
    row = (slot // 3) % 3
    x = 20 + col * (width + 12)
    y = 20 + row * (height + 36)

    def _patched_init(self, *args, **kwargs):
        kwargs["fullscreen"] = False
        kwargs["resolution"] = (width, height)
        kwargs["placement"] = (x, y)
        orig_init(self, *args, **kwargs)
        self._arguments["-sound"] = "0"

    sc2process.SC2Process.__init__ = _patched_init


def _play_one(task: dict) -> dict:
    os.environ.setdefault("SC2PATH", task["sc2path"])
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["TRAIN_EARLY_SURRENDER"] = "1"
    os.environ["SHOW_WINRATE_CHAT"] = "0"
    if task["record_dir"]:
        os.environ["STRATEGY_RECORD"] = task["record_dir"]

    _patch_sc2_minimal_window(task["slot"], task["width"], task["height"])

    from sc2.data import AIBuild, Difficulty, Race
    from sc2.main import run_game
    from sc2.maps import Map
    from sc2.player import Bot, Computer
    from bot.hybrid_bot import TerranHybridBot

    t0 = time.perf_counter()
    try:
        bot = TerranHybridBot(micro_mode="rl", surrenders=True)
        result = run_game(
            Map(Path(task["map_path"])),
            [
                Bot(Race.Terran, bot),
                Computer(Race[task["race"]], Difficulty[task["difficulty"]], ai_build=AIBuild.RandomBuild),
            ],
            realtime=False,
            random_seed=task["seed"],
            game_time_limit=1800,
        )
        wall = time.perf_counter() - t0
        return {
            "idx": task["idx"],
            "race": task["race"],
            "map": task["map_name"],
            "result": result.name if result is not None else "None",
            "game_s": float(getattr(bot, "time", 0.0)),
            "wall_s": wall,
            "error": None,
        }
    except Exception as exc:
        return {
            "idx": task["idx"],
            "race": task["race"],
            "map": task["map_name"],
            "result": "Error",
            "game_s": 0.0,
            "wall_s": time.perf_counter() - t0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=2, help="concurrent retail SC2 instances")
    ap.add_argument("--games", type=int, default=4, help="total games to play")
    ap.add_argument("--difficulty", default="CheatInsane")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--sc2path", default=os.environ.get("SC2PATH", DEFAULT_SC2PATH))
    ap.add_argument("--record-dir", default="", help="optional STRATEGY_RECORD directory")
    args = ap.parse_args()

    if args.record_dir:
        Path(args.record_dir).mkdir(parents=True, exist_ok=True)

    tasks = []
    for i in range(args.games):
        mname = DEFAULT_MAPS[i % len(DEFAULT_MAPS)]
        race = DEFAULT_RACES[i % len(DEFAULT_RACES)]
        tasks.append({
            "idx": i,
            "slot": i % args.jobs,
            "map_name": mname,
            "map_path": str(_find_map(mname)),
            "race": race,
            "difficulty": args.difficulty,
            "seed": 1000 + i,
            "width": args.width,
            "height": args.height,
            "sc2path": args.sc2path,
            "record_dir": args.record_dir,
        })

    print(f"=== Retail 5.0.16 bench: jobs={args.jobs}, games={args.games}, diff={args.difficulty}, win={args.width}x{args.height} ===", flush=True)
    t_start = time.perf_counter()
    results = []
    pending = list(tasks)
    free_slots = list(range(args.jobs))
    in_flight: dict = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        while pending or in_flight:
            while pending and free_slots:
                slot = free_slots.pop(0)
                t = pending.pop(0)
                t["slot"] = slot
                in_flight[pool.submit(_play_one, t)] = slot
            done = next(as_completed(list(in_flight)))
            slot = in_flight.pop(done)
            free_slots.append(slot)
            r = done.result()
            results.append(r)
            status = r["result"] if not r["error"] else f"ERR({r['error']})"
            print(
                f"  [{len(results)}/{args.games}] {status:8s} {r['map']:16s} vs {r['race']:7s} "
                f"game={r['game_s']/60:4.1f}m wall={r['wall_s']:5.1f}s",
                flush=True,
            )
    total_wall = time.perf_counter() - t_start
    wins = sum(r["result"] == "Victory" for r in results)
    losses = sum(r["result"] == "Defeat" for r in results)
    errs = sum(r["error"] is not None for r in results)
    gph = (len(results) - errs) / max(1e-6, total_wall / 3600.0)
    print(
        f"SUMMARY jobs={args.jobs}: {wins}W-{losses}L-{errs}E in {total_wall:.1f}s "
        f"=> {gph:.1f} games/hour",
        flush=True,
    )
    return 0 if errs == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
