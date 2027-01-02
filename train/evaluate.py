#!/usr/bin/env python3
"""Fixed evaluation protocol for micro policies.

The win rate printed during training is not a measurement of the policy. It is
the *sampling* policy (exploration noise included) over a sliding 50-episode
window, on whichever mix of stages the curriculum happened to be serving. This
module is the measurement:

* **Deterministic policy.** Greedy argmax, the same thing the ladder bot runs.
* **The same fights for everyone.** Episode ``i`` of a scenario is generated
  from a seed that depends only on the protocol seed, the scenario name and
  ``i`` -- unit counts, positions and the direction the fight faces. Every
  policy therefore meets the identical set of layouts, so a difference between
  two rows is not a difference in luck of the draw.
* **Ladder conditions.** One decision every 8 game frames, Stimpack really
  researched, the mask built by the shared ``group_masks``.
* **An interval, not a point.** Wilson score interval on the win rate; with 100
  episodes its half-width is about 10 points, so that is the resolution of any
  claim made from a single cell.

Usage::

    python -m train.evaluate --policy scripted --policy attack \
        --policy old=ckpt:~/sc2/checkpoints/ckpt_001085550.pt \
        --policy shipped=onnx:models/policy.onnx \
        --episodes 100 --out eval.json
    python -m train.evaluate --report eval_a.json eval_b.json

Policy specs: ``scripted`` (bot/micro/scripted.py), ``attack`` (every unit
attacks its nearest enemy every step -- the "no micro" reference),
``kite[:RADIUS]`` (attack-move that steps back from an enemy within RADIUS
while reloading), ``ckpt:PATH`` (a training checkpoint, greedy) and
``onnx:PATH`` (an exported graph through the bot's own ``OnnxPolicy``).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import zlib
from pathlib import Path

DEFAULT_SCENARIOS = ("even_fight", "slight_disadvantage", "outnumbered")
DEFAULT_SEED = 20261117


# ----------------------------------------------------------------------
# statistics (pure; tested offline)
# ----------------------------------------------------------------------


def wilson_interval(wins: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because it stays inside [0, 1] and
    behaves at the extremes, which is where a micro policy on a hard scenario
    lives: 0 wins out of 100 is not "0% +- 0%".
    """
    if total <= 0:
        return 0.0, 1.0
    p = wins / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def episode_seed(base_seed: int, scenario: str, index: int) -> int:
    """Seed for episode ``index`` of ``scenario``. Independent of the policy
    and of Python's per-process string hashing."""
    return zlib.crc32(f"{base_seed}:{scenario}:{index}".encode("utf-8"))


def summarise(policy: str, scenario: str, outcomes: list[dict]) -> dict:
    """Aggregate per-episode results into one table cell."""
    n = len(outcomes)
    count = {k: sum(1 for o in outcomes if o["outcome"] == k) for k in ("win", "loss", "timeout", "draw")}
    lo, hi = wilson_interval(count["win"], n)
    mean = lambda key: (sum(o[key] for o in outcomes) / n) if n else 0.0  # noqa: E731
    return {
        "policy": policy,
        "scenario": scenario,
        "episodes": n,
        "wins": count["win"],
        "losses": count["loss"],
        "timeouts": count["timeout"],
        "draws": count["draw"],
        "win_rate": count["win"] / n if n else 0.0,
        "wilson_lo": lo,
        "wilson_hi": hi,
        "mean_seconds": mean("seconds"),
        "mean_allies_left": mean("allies_left"),
        "mean_enemies_left": mean("enemies_left"),
        "outcomes": "".join(o["outcome"][0].upper() for o in outcomes),
    }


def format_table(cells: list[dict]) -> str:
    """Markdown table: one row per policy, one column per scenario."""
    scenarios: list[str] = []
    policies: list[str] = []
    for c in cells:
        if c["scenario"] not in scenarios:
            scenarios.append(c["scenario"])
        if c["policy"] not in policies:
            policies.append(c["policy"])
    by = {(c["policy"], c["scenario"]): c for c in cells}
    lines = ["| policy | " + " | ".join(scenarios) + " |", "|---|" + "---|" * len(scenarios)]
    for p in policies:
        row = []
        for s in scenarios:
            c = by.get((p, s))
            if c is None:
                row.append("-")
            else:
                row.append(
                    f"{c['win_rate']:.0%} [{c['wilson_lo']:.0%}, {c['wilson_hi']:.0%}] "
                    f"({c['wins']}/{c['episodes']})"
                )
        lines.append(f"| {p} | " + " | ".join(row) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# policies
# ----------------------------------------------------------------------


MAX_EMPTY_GAMES = 3


class ScriptedPolicy:
    def __init__(self):
        from bot.micro.scripted import ScriptedMicro

        self._micro = ScriptedMicro()

    def act(self, obs, masks, allies, enemies, spec):
        # Called the way bot/hybrid_bot.py calls it.
        return self._micro.act_group(allies, allies, enemies, can_stim=spec.stim)


class AttackPolicy:
    """No micro at all: everyone shoots the nearest enemy."""

    def act(self, obs, masks, allies, enemies, spec):
        from bot.micro.actions import MicroAction

        return [int(MicroAction.ATTACK_NEAREST)] * len(allies)


def kite_actions(units, enemies, masks, *, radius: float) -> list[int]:
    """Stim when legal, shoot the nearest enemy, step away from it while reloading.

    The step back is taken only when that enemy is within ``radius``. This is
    the reference for "is there anything to gain over attack-move here": it is
    attack-move plus the one habit a human adds against melee units, and it
    reads nothing the policy's observation does not contain.
    """
    from bot.micro.actions import MicroAction
    from bot.micro.actions import compass as _compass

    out = []
    for unit, mask in zip(units, masks):
        if mask[int(MicroAction.STIM)]:
            out.append(int(MicroAction.STIM))
            continue
        action = int(MicroAction.ATTACK_NEAREST)
        if enemies and float(getattr(unit, "weapon_cooldown", 0.0)) > 0.0:
            ux, uy = float(unit.position.x), float(unit.position.y)
            foe = min(
                enemies,
                key=lambda e: ((e.position.x - ux) ** 2 + (e.position.y - uy) ** 2, e.tag),
            )
            dx, dy = ux - float(foe.position.x), uy - float(foe.position.y)
            if dx * dx + dy * dy <= radius * radius:
                action = _compass(dx, dy)
        out.append(action)
    return out


class KitePolicy:
    def __init__(self, radius: float = 2.5):
        self.radius = float(radius)

    def act(self, obs, masks, allies, enemies, spec):
        return kite_actions(allies, enemies, masks, radius=self.radius)


class OnnxEvalPolicy:
    def __init__(self, path: str):
        from bot.micro.rl_policy import OnnxPolicy

        self._policy = OnnxPolicy(path)

    def act(self, obs, masks, allies, enemies, spec):
        return self._policy.act(obs, masks).tolist()


class SharpPolicy:
    """Another policy with target choice and stepping out of splash added by rule."""

    def __init__(self, inner):
        self._inner = inner

    def act(self, obs, masks, allies, enemies, spec):
        from bot.micro.targeting import sharpen

        return sharpen(allies, enemies, self._inner.act(obs, masks, allies, enemies, spec))


class KeepRangePolicy:
    """Another policy that also backs off from short-ranged shooters while it reloads."""

    def __init__(self, inner):
        self._inner = inner

    def act(self, obs, masks, allies, enemies, spec):
        from bot.micro.targeting import keep_range

        return keep_range(allies, enemies, self._inner.act(obs, masks, allies, enemies, spec))


class MultiCraftPolicy:
    """Unified teacher: delegates Bio (Marine/Marauder) to ``inner`` (e.g.
    shipped ``policy.onnx``) and delegates Vikings/Hellions/Hellbats/Thors to
    ``bot.micro.craft`` mapped onto the 14 discrete ``MicroAction`` ids."""

    def __init__(self, inner):
        self._inner = inner

    def act(self, obs, masks, allies, enemies, spec):
        from bot.common.unit_types import unit_type_name
        from bot.micro import craft
        from bot.micro.actions import MicroAction, compass as _compass

        base = self._inner.act(obs, masks, allies, enemies, spec)
        out = list(base)
        for i, unit in enumerate(allies):
            uname = unit_type_name(unit).upper()
            if uname not in craft.CRAFT:
                continue
            o = craft.order(unit, enemies, lambda x, y: True, frames=4.0)
            if o.spot is not None:
                dx = float(o.spot[0]) - float(unit.position.x)
                dy = float(o.spot[1]) - float(unit.position.y)
                out[i] = _compass(dx, dy)
            elif o.target is not None:
                out[i] = int(MicroAction.ATTACK_BEST) if masks[i, int(MicroAction.ATTACK_BEST)] else int(MicroAction.ATTACK_NEAREST)
            elif enemies:
                # Close distance toward nearest attackable enemy
                attackable = [e for e in enemies if craft.reach(craft.CRAFT[uname], e) > 0.0] or list(enemies)
                foe = min(attackable, key=lambda e: ((e.position.x - unit.position.x) ** 2 + (e.position.y - unit.position.y) ** 2, e.tag))
                out[i] = _compass(float(foe.position.x) - float(unit.position.x), float(foe.position.y) - float(unit.position.y))
        return out


class CheckpointPolicy:
    def __init__(self, path: str):
        from train.mappo import MAPPO

        self._agent = MAPPO.from_checkpoint(path, device="cpu")

    def act(self, obs, masks, allies, enemies, spec):
        return self._agent.select_actions(obs, masks, deterministic=True)[0].tolist()


def parse_policy(arg: str) -> tuple[str, str]:
    """``name=spec`` or just ``spec`` -> ``(name, spec)``."""
    if "=" in arg:
        name, spec = arg.split("=", 1)
        return name.strip(), spec.strip()
    spec = arg.strip()
    if spec.startswith("kite"):
        name = spec.replace(":", "_")
    else:
        name = Path(spec.split(":", 1)[1]).stem if ":" in spec else spec
    return name, spec


def load_policy(spec: str):
    if spec == "scripted":
        return ScriptedPolicy()
    if spec == "attack":
        return AttackPolicy()
    kind, _, path = spec.partition(":")
    if kind == "sharp":
        return SharpPolicy(load_policy(path))
    if kind == "range":
        return KeepRangePolicy(load_policy(path))
    if kind == "multi_craft":
        return MultiCraftPolicy(load_policy(path))
    if kind == "kite":
        return KitePolicy(float(path)) if path else KitePolicy()
    path = str(Path(path).expanduser())
    if kind == "onnx":
        return OnnxEvalPolicy(path)
    if kind == "ckpt":
        return CheckpointPolicy(path)
    raise ValueError(f"unknown policy spec: {spec!r}")


# ----------------------------------------------------------------------
# running
# ----------------------------------------------------------------------


def run_protocol(
    policies: list[tuple[str, object]],
    scenarios: list[str],
    *,
    episodes: int,
    seed: int = DEFAULT_SEED,
    stim: bool = True,
    enemy_attacks: bool = True,
    rotate: bool = True,
    decision_frames: int = 8,
    map_name: str = "Flat64",
    progress=print,
) -> list[dict]:
    """Play every (policy, scenario) cell and return one summary per cell."""
    from sc2 import maps
    from sc2.data import Difficulty, Race
    from sc2.main import run_game
    from sc2.player import Bot, Computer

    from train.env import ScenarioBot
    from train.episode import sample_episode
    from train.scenarios import all_scenarios

    known = all_scenarios()
    unknown = [s for s in scenarios if s not in known]
    if unknown:
        raise ValueError(f"unknown scenario(s) {unknown}; choose from {sorted(known)}")
    plan = [
        (name, policy, scenario, i)
        for name, policy in policies
        for scenario in scenarios
        for i in range(episodes)
    ]
    outcomes: dict = {}
    state = {"cursor": 0}

    class EvalBot(ScenarioBot):
        def next_episode(self):
            if state["cursor"] >= len(plan):
                return None
            name, policy, scenario, i = plan[state["cursor"]]
            self._policy = policy
            return sample_episode(
                known[scenario],
                random.Random(episode_seed(seed, scenario, i)),
                rotate=rotate,
                stim_prob=1.0 if stim else 0.0,
                attack_prob=1.0 if enemy_attacks else 0.0,
            )

        def decide(self, obs, masks, allies, enemies):
            return self._policy.act(obs, masks, allies, enemies, self._spec)

        def on_episode_end(self, result):
            name, _, scenario, i = plan[state["cursor"]]
            outcomes.setdefault((name, scenario), []).append(
                {
                    "outcome": result.outcome,
                    "seconds": result.seconds,
                    "allies_left": result.allies_left,
                    "enemies_left": result.enemies_left,
                }
            )
            state["cursor"] += 1
            if (i + 1) % 25 == 0 or i + 1 == episodes:
                done = outcomes[(name, scenario)]
                wins = sum(1 for o in done if o["outcome"] == "win")
                progress(f"  {name:<24} {scenario:<20} {wins:>3}/{len(done):<3} wins")

    games = empty_games = 0
    while state["cursor"] < len(plan):
        games += 1
        before = state["cursor"]
        run_game(
            maps.get(map_name),
            [Bot(Race.Terran, EvalBot(decision_frames=decision_frames)),
             Computer(Race.Terran, Difficulty.VeryEasy)],
            realtime=False,
            random_seed=seed + games,
        )
        # Now and then the idle built-in player concedes as the game starts.
        # That costs one game; the same thing over and over is a real fault.
        empty_games = empty_games + 1 if state["cursor"] == before else 0
        if empty_games >= MAX_EMPTY_GAMES:
            raise RuntimeError(f"{empty_games} games in a row ended without a single episode")

    return [
        summarise(name, scenario, outcomes.get((name, scenario), []))
        for name, _ in policies
        for scenario in scenarios
    ]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--policy", action="append", default=[], help="[name=]spec; repeatable")
    p.add_argument("--scenarios", default=",".join(DEFAULT_SCENARIOS))
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--stim", choices=("on", "off"), default="on")
    p.add_argument("--enemy", choices=("attack", "hold"), default="attack")
    p.add_argument("--no-rotate", action="store_true", help="always face east (the old layout)")
    p.add_argument("--decision-frames", type=int, default=8)
    p.add_argument("--map", default="Flat64")
    p.add_argument("--out", default=None, help="write the results as JSON")
    p.add_argument("--report", nargs="+", metavar="JSON", help="print tables from result files")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.report:
        groups: dict = {}
        for path in args.report:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            key = json.dumps(data["protocol"], sort_keys=True)
            groups.setdefault(key, []).extend(data["cells"])
        for key, cells in groups.items():
            print(f"protocol: {key}")
            print(format_table(cells))
            print()
        return 0

    if not args.policy:
        print("error: at least one --policy is required", file=sys.stderr)
        return 2

    named = [parse_policy(a) for a in args.policy]
    policies = [(name, load_policy(spec)) for name, spec in named]
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    protocol = {
        "seed": args.seed,
        "episodes": args.episodes,
        "stim": args.stim,
        "enemy": args.enemy,
        "rotate": not args.no_rotate,
        "decision_frames": args.decision_frames,
        "map": args.map,
        "deterministic": True,
    }
    started = time.time()
    cells = run_protocol(
        policies,
        scenarios,
        episodes=args.episodes,
        seed=args.seed,
        stim=args.stim == "on",
        enemy_attacks=args.enemy == "attack",
        rotate=not args.no_rotate,
        decision_frames=args.decision_frames,
        map_name=args.map,
    )
    print(f"protocol: {json.dumps(protocol, sort_keys=True)}")
    print(format_table(cells))
    print(f"({time.time() - started:.0f} s)")
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {"protocol": protocol, "policies": dict(named), "cells": cells}, indent=1
            ),
            encoding="utf-8",
        )
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
