"""v1.5.0 Self-Play, Head-to-Head & Exploiter League runner.

Pits our current 5-layer ONNX Terran bot against itself, older baselines
(e.g. pure-rules macro/strategy/battle), or specialized Exploiter archetypes
in parallel 1v1 matches, while optionally recording games for RL updates.

    python -m evaluation.league --opponents rules,self,exploiter_mech_air,exploiter_proxy \\
        --maps AutomatonLE,KairosJunctionLE,BlueshiftLE --games 3 --jobs 5

Each 1v1 match spawns 2 SC2 processes, so ``--jobs 6`` saturates 12 CPU threads.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import time
import traceback
from typing import Mapping, Sequence

import numpy as np


# Specialized Exploiter / League opponent profiles (pure Terran configs).
LEAGUE_PROFILES: dict[str, dict[str, str | None]] = {
    "self": {
        "opening": "auto",
        "micro": "rl",
        "strategy": "default",
        "macro_tools": "default",
        "battle": "default",
        "changes": "",
    },
    "rules": {
        "opening": "auto",
        "micro": "rl",
        "strategy": "off",
        "macro_tools": "off",
        "battle": "off",
        "changes": "",
    },
    "scripted": {
        "opening": "auto",
        "micro": "scripted",
        "strategy": "off",
        "macro_tools": "off",
        "battle": "off",
        "changes": "",
    },
    "exploiter_mech_air": {
        "opening": "mech_air",
        "micro": "rl",
        "strategy": "off",
        "macro_tools": "default",
        "battle": "default",
        "changes": "",
    },
    "exploiter_2base_tanks": {
        "opening": "tanks",
        "micro": "rl",
        "strategy": "off",
        "macro_tools": "default",
        "battle": "default",
        "changes": "attack_army_supply=36,third_base_seconds=600",
    },
    "exploiter_proxy": {
        "opening": "proxy",
        "micro": "rl",
        "strategy": "off",
        "macro_tools": "off",
        "battle": "off",
        "changes": "",
    },
    "exploiter_marines": {
        "opening": "marines",
        "micro": "rl",
        "strategy": "off",
        "macro_tools": "off",
        "battle": "off",
        "changes": "",
    },
    # Cross-race cheese / harass Exploiters (backed by evaluation.sparring.PARTNERS).
    "cheese_cannon": {"sparring": "cannon"},
    "cheese_cannon_creep": {"sparring": "cannon_creep"},
    "cheese_proxy_gate": {"sparring": "proxy_gate"},
    "cheese_proxy_barracks": {"sparring": "proxy_barracks"},
    "cheese_proxy_bunker": {"sparring": "proxy_bunker"},
    "cheese_main_bunker": {"sparring": "main_bunker"},
    "cheese_twelve_pool": {"sparring": "twelve_pool"},
    "cheese_worker_rush": {"sparring": "worker_rush"},
    "cheese_probe_duel": {"sparring": "probe_duel"},
    "cheese_reaper_hellion": {"sparring": "reaper_hellion"},
    "cheese_blink_phoenix": {"sparring": "blink_phoenix"},
}


def pfsp_weights(win_rates: Mapping[str, float], *, power: float = 2.0, floor: float = 0.05) -> dict[str, float]:
    """AlphaStar Prioritized Fictitious Self-Play (PFSP) sampling probabilities.

    Opponents that beat the hero more often receive quadratically higher weight
    ``(1 - p)^power``, with a small floor so mastered opponents are still
    revisited occasionally to prevent forgetting.
    """
    if not win_rates:
        return {}
    raw = {k: max(floor, (1.0 - max(0.0, min(1.0, float(p)))) ** power) for k, p in win_rates.items()}
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}


def _build_bot(profile: dict[str, str | None], *, record_prefix: str = ""):
    """Instantiate a TerranHybridBot under isolated env overrides for one side."""
    from bot.hybrid_bot import TerranHybridBot

    saved = {
        k: os.environ.get(k)
        for k in (
            "STRATEGY_MODEL", "MACRO_TOOLS_MODEL", "BATTLE_MODEL",
            "STRATEGY_RECORD", "MACRO_TOOLS_RECORD", "BATTLE_RECORD",
            "OPENING", "MACRO_CHANGES", "MICRO_MODE",
        )
    }
    try:
        for env_key, prof_key in (
            ("STRATEGY_MODEL", "strategy"),
            ("MACRO_TOOLS_MODEL", "macro_tools"),
            ("BATTLE_MODEL", "battle"),
        ):
            val = profile.get(prof_key, "default")
            if val == "default" or val is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = val

        for rec_key in ("STRATEGY_RECORD", "MACRO_TOOLS_RECORD", "BATTLE_RECORD"):
            if record_prefix:
                os.environ[rec_key] = os.path.join(record_prefix, rec_key.lower())
            else:
                os.environ.pop(rec_key, None)

        os.environ["MICRO_MODE"] = str(profile.get("micro") or "rl")
        os.environ["OPENING"] = str(profile.get("opening") or "auto")
        os.environ["MACRO_CHANGES"] = str(profile.get("changes") or "")
        bot = TerranHybridBot(
            micro_mode=str(profile.get("micro") or "rl"),
            opening=str(profile.get("opening") or "auto"),
            surrenders=False,
        )
        bot.changes = str(profile.get("changes") or "")
        return bot
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _play_match(job: dict) -> dict:
    from sc2 import maps
    from sc2.data import Race
    from sc2.main import run_game
    from sc2.player import Bot
    from evaluation.arena import larger_ws_messages

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    hero = _build_bot(job["hero"], record_prefix=job["record_dir"])
    villain = _build_bot(job["villain"], record_prefix="")
    # Note: TerranHybridBot loads models in on_start(); pin each side's env cleanly
    # by pre-capturing resolved model paths before run_game starts both bots.
    t0 = time.perf_counter()
    error = None
    res = None
    try:
        with larger_ws_messages():
            res = run_game(
                maps.get(job["map"]),
                [
                    Bot(Race.Terran, hero, name="hero"),
                    Bot(Race.Terran, villain, name=job["opponent"]),
                ],
                realtime=False,
                random_seed=job["seed"],
                game_time_limit=job["limit"],
            )
    except Exception as exc:
        traceback.print_exc()
        error = f"{type(exc).__name__}: {exc}"
    wall = time.perf_counter() - t0
    hero_res = res[0].name if isinstance(res, list) and res and res[0] is not None else (
        res.name if hasattr(res, "name") else "Error"
    )
    return {
        "opponent": job["opponent"],
        "map": job["map"],
        "seed": job["seed"],
        "result": hero_res,
        "won": hero_res == "Victory",
        "tie": hero_res == "Tie",
        "game_s": round(float(getattr(hero, "time", 0.0)), 1),
        "wall_s": round(wall, 1),
        "error": error,
    }


def _build_pinned_bot(profile: dict[str, str | None], *, record_dir: str = ""):
    """Subclass TerranHybridBot so two bots in the same process keep distinct configs."""
    from bot.hybrid_bot import TerranHybridBot

    rec_overrides = {
        "STRATEGY_RECORD": os.path.join(record_dir, "strategy") if record_dir else None,
        "MACRO_TOOLS_RECORD": os.path.join(record_dir, "macro_tools") if record_dir else None,
        "BATTLE_RECORD": os.path.join(record_dir, "battle") if record_dir else None,
    }

    class _LeagueBot(TerranHybridBot):
        async def on_start(self) -> None:
            saved = {}
            overrides = {
                "STRATEGY_MODEL": None if profile.get("strategy") in (None, "default") else profile["strategy"],
                "MACRO_TOOLS_MODEL": None if profile.get("macro_tools") in (None, "default") else profile["macro_tools"],
                "BATTLE_MODEL": None if profile.get("battle") in (None, "default") else profile["battle"],
                **rec_overrides,
                "MACRO_CHANGES": str(profile.get("changes") or ""),
            }
            for k, v in overrides.items():
                saved[k] = os.environ.get(k)
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = str(v)
            try:
                await super().on_start()
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

        async def on_end(self, game_result) -> None:
            saved = {}
            for k, v in rec_overrides.items():
                saved[k] = os.environ.get(k)
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = str(v)
            try:
                await super().on_end(game_result)
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    b = _LeagueBot(
        micro_mode=str(profile.get("micro") or "rl"),
        opening=str(profile.get("opening") or "auto"),
        surrenders=False,
    )
    b.changes = str(profile.get("changes") or "")
    return b


def _play_match_isolated(job: dict) -> dict:
    if os.environ.get("SC2PATH", "").startswith("/"):
        os.environ.setdefault("SC2_WSL_DETECT", "0")
        os.environ.setdefault("SC2PF", "Linux")
    from sc2 import maps
    from sc2.data import Race
    from sc2.main import run_game
    from sc2.player import Bot
    from evaluation.arena import larger_ws_messages

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    hero = _build_pinned_bot(job["hero"], record_dir=job["record_dir"])
    sparring_name = job["villain"].get("sparring")
    if sparring_name:
        from evaluation.sparring import PARTNERS
        partner = PARTNERS[sparring_name]()
        villain_player = Bot(partner.plays, partner, name=job["opponent"])
    else:
        villain = _build_pinned_bot(job["villain"], record_dir=job.get("villain_record_dir", ""))
        villain_player = Bot(Race.Terran, villain, name=job["opponent"])
    t0 = time.perf_counter()
    error = None
    res = None
    try:
        with larger_ws_messages():
            res = run_game(
                maps.get(job["map"]),
                [
                    Bot(Race.Terran, hero, name="hero"),
                    villain_player,
                ],
                realtime=False,
                random_seed=job["seed"],
                game_time_limit=job["limit"],
            )
    except Exception as exc:
        traceback.print_exc()
        error = f"{type(exc).__name__}: {exc}"
    wall = time.perf_counter() - t0
    hero_res = res[0].name if isinstance(res, list) and res and res[0] is not None else (
        res.name if hasattr(res, "name") else "Error"
    )
    return {
        "opponent": job["opponent"],
        "map": job["map"],
        "seed": job["seed"],
        "result": hero_res,
        "won": hero_res == "Victory",
        "tie": hero_res == "Tie",
        "game_s": round(float(getattr(hero, "time", 0.0)), 1),
        "wall_s": round(wall, 1),
        "error": error,
    }


def _worker_entry(job: dict, q) -> None:
    q.put(_play_match_isolated(job))


def _play_match_with_timeout(job: dict) -> dict:
    import multiprocessing as mp

    # Always use 'spawn' (never 'fork' inside ThreadPoolExecutor!), so each 1v1
    # worker gets a clean interpreter, fresh Portconfig() RNG, and no thread-fork deadlock.
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker_entry, args=(job, q))
    t0 = time.perf_counter()
    p.start()
    wall_timeout = max(480.0, float(job["limit"]) * 0.75)
    p.join(timeout=wall_timeout)
    if p.is_alive():
        p.kill()
        p.join(timeout=5.0)
        return {
            "opponent": job["opponent"],
            "map": job["map"],
            "seed": job["seed"],
            "result": "Error",
            "won": False,
            "tie": False,
            "game_s": 0.0,
            "wall_s": round(time.perf_counter() - t0, 1),
            "error": f"TimeoutError: match exceeded {wall_timeout:.0f}s wall limit",
        }
    if not q.empty():
        return q.get()
    return {
        "opponent": job["opponent"],
        "map": job["map"],
        "seed": job["seed"],
        "result": "Error",
        "won": False,
        "tie": False,
        "game_s": 0.0,
        "wall_s": round(time.perf_counter() - t0, 1),
        "error": f"WorkerExited: code {p.exitcode}",
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--opponents", default="rules,exploiter_mech_air,exploiter_2base_tanks,exploiter_proxy")
    ap.add_argument("--maps", default="AutomatonLE,KairosJunctionLE,BlueshiftLE")
    ap.add_argument("--games", type=int, default=2, help="games per (opponent, map)")
    ap.add_argument("--jobs", type=int, default=5, help="parallel 1v1 matches (2 SC2 procs each)")
    ap.add_argument("--limit", type=int, default=1500, help="game time limit in seconds")
    ap.add_argument("--out", default="", help="optional JSONL output path")
    ap.add_argument("--record-dir", default="", help="optional dir to record hero games for RL")
    ap.add_argument("--exploiter-model", default="", help="optional path to neural_exploiter strategy.onnx")
    args = ap.parse_args(argv)

    profiles = dict(LEAGUE_PROFILES)
    if args.exploiter_model:
        profiles["neural_exploiter"] = {
            "opening": "auto",
            "micro": "rl",
            "strategy": args.exploiter_model,
            "macro_tools": "default",
            "battle": "default",
            "changes": "",
        }

    opps = [o.strip() for o in args.opponents.split(",") if o.strip()]
    map_list = [m.strip() for m in args.maps.split(",") if m.strip()]
    for o in opps:
        if o not in profiles:
            ap.error(f"unknown opponent {o}; choose from {', '.join(profiles)}")

    hero_prof = profiles["self"]
    jobs = []
    seed = 2000
    for opp in opps:
        for m in map_list:
            for _ in range(args.games):
                jobs.append({
                    "opponent": opp,
                    "map": m,
                    "seed": seed,
                    "limit": args.limit,
                    "hero": hero_prof,
                    "villain": profiles[opp],
                    "record_dir": args.record_dir,
                })
                seed += 1

    print(f"=== v1.5.0 League: {len(jobs)} matches ({len(opps)} opponents x {len(map_list)} maps x {args.games}) with {args.jobs} jobs ===", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = [pool.submit(_play_match_with_timeout, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            tag = "W" if r["won"] else ("T" if r["tie"] else ("E" if r["error"] else "L"))
            print(f"  [{len(rows)}/{len(jobs)}] {tag} vs {r['opponent']:21s} {r['map']:16s} {r['game_s']/60:4.1f}m ({r['wall_s']:5.1f}s)", flush=True)
            if args.out:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                with open(args.out, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r) + "\n")

    print("\n=== League Summary & PFSP Next-Round Weights ===", flush=True)
    win_rates: dict[str, float] = {}
    for opp in opps:
        sub = [r for r in rows if r["opponent"] == opp and not r["error"]]
        wins = sum(r["won"] for r in sub)
        ties = sum(r["tie"] for r in sub)
        wr = wins / len(sub) if sub else 0.0
        win_rates[opp] = wr
        print(f"  vs {opp:22s}: {wins:2d}W - {ties}T - {len(sub)-wins-ties:2d}L  ({wr:5.1%})", flush=True)
    weights = pfsp_weights(win_rates)
    print("  PFSP sampling weights:", {k: round(v, 3) for k, v in weights.items()}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
