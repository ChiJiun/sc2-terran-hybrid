"""Sparring partners: the early attacks the built-in AI never makes.

The built-in AI attacks early at most from its own base. People, and bots on the
ladder, also build Photon Cannons in your mineral line, put Barracks and
Gateways next to your base, or send every worker across at the start. These are
small, deliberately plain versions of those attacks to measure the defence
against.

    python -m evaluation.sparring --opponent cannon,proxy_gate --games 3 \\
        --micro rl --model models/policy.onnx --out results.jsonl

Two StarCraft II processes run per game, one for each side. A win against these
says that the plain form of the attack is held, no more than that.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

from sc2.bot_ai import BotAI
from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId as U


class _Partner(BotAI):
    """What they share: train workers up to a number, attack what is there."""

    max_workers = 16

    @property
    def target(self):
        if self.enemy_structures:
            return self.enemy_structures.closest_to(self.enemy_start_locations[0]).position
        return self.enemy_start_locations[0]

    def make_workers(self, worker: U) -> None:
        if self.supply_workers + self.already_pending(worker) < self.max_workers:
            for hall in self.townhalls.ready.idle:
                if self.can_afford(worker):
                    hall.train(worker)

    def attack_with(self, units, *, reissue: bool) -> None:
        for unit in units:
            if unit.is_idle or reissue:
                unit.attack(self.target)


class CannonRush(_Partner):
    """Forge first, then a Pylon and Cannons creeping into the enemy natural and
    main, with Zealots once the money is there."""

    plays = Race.Protoss
    max_workers = 18
    max_cannons = 8

    def __init__(self):
        super().__init__()
        self.probe = None

    async def on_step(self, iteration: int) -> None:
        if not self.townhalls:
            self.attack_with(self.units, reissue=iteration % 40 == 0)
            return
        self.make_workers(U.PROBE)
        if iteration % 8 == 0:
            await self.distribute_workers()
        nexus = self.townhalls.first
        pylons = self.structures(U.PYLON)
        if not pylons and not self.already_pending(U.PYLON):
            if self.can_afford(U.PYLON):
                await self.build(U.PYLON, near=nexus.position.towards(self.game_info.map_center, 6))
            return
        if not self.structures(U.FORGE) and not self.already_pending(U.FORGE):
            if pylons.ready and self.can_afford(U.FORGE):
                await self.build(U.FORGE, near=pylons.ready.first)
        probe = self.workers.find_by_tag(self.probe) if self.probe else None
        if probe is None and self.workers and self.time > 20:
            probe = self.workers.random
            self.probe = probe.tag
        if probe is None:
            return
        home = self.enemy_start_locations[0]
        # Behind the mineral line first, then at the front of the main.
        fields = self.mineral_field.closer_than(10, home)
        spot = home.towards(fields.center, 9) if fields else home
        forward = pylons.closer_than(25, home)
        cannons = self.structures(U.PHOTONCANNON)
        if probe.distance_to(home) > 25 and not probe.is_constructing_scv:
            probe.move(spot)
            return
        if len(forward) < 1 + len(cannons) // 3:
            if self.can_afford(U.PYLON):
                near = spot if not forward else home.towards(spot, 5)
                await self.build(U.PYLON, near=near, build_worker=probe, max_distance=10)
        elif self.structures(U.FORGE).ready and forward.ready and len(cannons) < self.max_cannons:
            if self.can_afford(U.PHOTONCANNON):
                power = forward.ready.closest_to(home)
                await self.build(U.PHOTONCANNON, near=power.position.towards(home, 3),
                                 build_worker=probe, max_distance=6)
        elif probe.is_idle:
            probe.move(spot)
        if len(cannons.ready) >= 3 and not self.structures(U.GATEWAY) and self.can_afford(U.GATEWAY):
            await self.build(U.GATEWAY, near=pylons.ready.closest_to(nexus))
        for gate in self.structures(U.GATEWAY).ready.idle:
            if self.can_afford(U.ZEALOT):
                gate.train(U.ZEALOT)
        zealots = self.units(U.ZEALOT)
        if len(zealots) >= 4:
            self.attack_with(zealots, reissue=iteration % 40 == 0)


class ProxyGate(_Partner):
    """Three Gateways outside the enemy natural, Zealots without a pause."""

    plays = Race.Protoss
    max_workers = 18

    def __init__(self):
        super().__init__()
        self.probe = None

    async def on_step(self, iteration: int) -> None:
        if not self.townhalls:
            self.attack_with(self.units, reissue=iteration % 40 == 0)
            return
        self.make_workers(U.PROBE)
        if iteration % 8 == 0:
            await self.distribute_workers()
        site = self.enemy_start_locations[0].towards(self.game_info.map_center, 48)
        probe = self.workers.find_by_tag(self.probe) if self.probe else None
        if probe is None and self.workers and self.time > 8:
            probe = self.workers.random
            self.probe = probe.tag
            probe.move(site)
        pylons = self.structures(U.PYLON)
        gates = self.structures(U.GATEWAY)
        if probe is not None and probe.distance_to(site) < 15:
            if not pylons:
                if self.can_afford(U.PYLON) and not self.already_pending(U.PYLON):
                    await self.build(U.PYLON, near=site, build_worker=probe)
            elif pylons.ready and len(gates) < 3 and self.can_afford(U.GATEWAY):
                await self.build(U.GATEWAY, near=pylons.ready.first, build_worker=probe)
        if gates and self.supply_left < 3 and not self.already_pending(U.PYLON):
            if self.can_afford(U.PYLON):
                await self.build(
                    U.PYLON, near=self.townhalls.first.position.towards(self.game_info.map_center, 6)
                )
        for gate in gates.ready.idle:
            if self.can_afford(U.ZEALOT):
                gate.train(U.ZEALOT)
        zealots = self.units(U.ZEALOT)
        if len(zealots) >= 3 or self.time > 240:
            self.attack_with(zealots, reissue=iteration % 40 == 0)


class TwelvePool(_Partner):
    """Spawning Pool before anything else, Zerglings for ever."""

    plays = Race.Zerg
    max_workers = 14

    async def on_step(self, iteration: int) -> None:
        lings = self.units(U.ZERGLING)
        self.attack_with(lings, reissue=iteration % 40 == 0)
        if not self.townhalls:
            return
        if iteration % 8 == 0:
            await self.distribute_workers()
        hall = self.townhalls.first
        pool = self.structures(U.SPAWNINGPOOL)
        if not pool and not self.already_pending(U.SPAWNINGPOOL):
            if self.can_afford(U.SPAWNINGPOOL):
                await self.build(
                    U.SPAWNINGPOOL, near=hall.position.towards(self.game_info.map_center, 6)
                )
            return
        for larva in self.larva:
            if self.supply_left < 2 and not self.already_pending(U.OVERLORD):
                if self.can_afford(U.OVERLORD):
                    larva.train(U.OVERLORD)
            elif pool.ready and self.can_afford(U.ZERGLING) and self.supply_left >= 1:
                larva.train(U.ZERGLING)
            elif self.supply_workers < self.max_workers and self.can_afford(U.DRONE):
                larva.train(U.DRONE)
        if pool.ready and not self.units(U.QUEEN) and hall.is_idle and self.can_afford(U.QUEEN):
            hall.train(U.QUEEN)
        for queen in self.units(U.QUEEN).idle:
            if queen.energy >= 25:
                queen(AbilityId.EFFECT_INJECTLARVA, hall)


class WorkerRush(_Partner):
    """Every worker but the ones being trained, from the first second."""

    plays = Race.Protoss
    max_workers = 30

    async def on_step(self, iteration: int) -> None:
        self.make_workers(U.PROBE)
        for probe in self.workers:
            if probe.is_idle or iteration == 0 or (iteration % 40 == 0 and not probe.is_attacking):
                probe.attack(self.target)


class ProxyBarracks(_Partner):
    """Three Barracks outside the enemy natural, Marines and SCVs."""

    plays = Race.Terran
    max_workers = 18

    def __init__(self):
        super().__init__()
        self.builders: list[int] = []

    async def on_step(self, iteration: int) -> None:
        marines = self.units(U.MARINE)
        if len(marines) >= 6 or self.time > 240:
            self.attack_with(marines, reissue=iteration % 40 == 0)
        if not self.townhalls:
            return
        self.make_workers(U.SCV)
        if iteration % 8 == 0:
            await self.distribute_workers()
        site = self.enemy_start_locations[0].towards(self.game_info.map_center, 48)
        if not self.builders and self.time > 18:
            self.builders = [w.tag for w in self.workers.random_group_of(3)]
            for w in self.workers.tags_in(self.builders):
                w.move(site)
        depots = self.structures.of_type({U.SUPPLYDEPOT, U.SUPPLYDEPOTLOWERED})
        want_depot = not depots or self.supply_left < 3
        if want_depot and not self.already_pending(U.SUPPLYDEPOT) and self.can_afford(U.SUPPLYDEPOT):
            await self.build(
                U.SUPPLYDEPOT, near=self.townhalls.first.position.towards(self.game_info.map_center, 6)
            )
        barracks = self.structures(U.BARRACKS)
        if depots.ready and len(barracks) < 3 and self.can_afford(U.BARRACKS):
            free = [w for w in self.workers.tags_in(self.builders)
                    if not w.is_constructing_scv and w.distance_to(site) < 20]
            if free:
                await self.build(U.BARRACKS, near=site, build_worker=free[0], placement_step=4)
        for rax in barracks.ready.idle:
            if self.can_afford(U.MARINE):
                rax.train(U.MARINE)


class ProxyBunker(_Partner):
    """One Barracks outside the enemy natural and Bunkers next to the natural
    itself, with four Marines in each."""

    in_main = False
    plays = Race.Terran
    max_workers = 18
    max_bunkers = 2

    def __init__(self):
        super().__init__()
        self.builders: list[int] = []

    async def on_step(self, iteration: int) -> None:
        marines = self.units(U.MARINE)
        if not self.townhalls:
            self.attack_with(marines, reissue=iteration % 40 == 0)
            return
        self.make_workers(U.SCV)
        if iteration % 8 == 0:
            await self.distribute_workers()
        home = self.enemy_start_locations[0]
        natural = min(
            (p for p in self.expansion_locations_list if p.distance_to(home) > 5),
            key=lambda p: p.distance_to(home),
        )
        site = home.towards(self.game_info.map_center, 48)
        spot = home.towards(natural, 10) if self.in_main else natural.towards(self.game_info.map_center, 8)
        if not self.builders and self.time > 18:
            self.builders = [w.tag for w in self.workers.random_group_of(2)]
        builders = [w for w in self.workers.tags_in(self.builders) if not w.is_constructing_scv]
        depots = self.structures.of_type({U.SUPPLYDEPOT, U.SUPPLYDEPOTLOWERED})
        want_depot = not depots or self.supply_left < 3
        if want_depot and not self.already_pending(U.SUPPLYDEPOT) and self.can_afford(U.SUPPLYDEPOT):
            await self.build(
                U.SUPPLYDEPOT, near=self.townhalls.first.position.towards(self.game_info.map_center, 6)
            )
        barracks = self.structures(U.BARRACKS)
        bunkers = self.structures(U.BUNKER)
        goal = spot if barracks.ready else site
        for w in builders:
            if w.distance_to(goal) > 12 and (iteration % 8 == 0):
                w.move(goal)
        free = [w for w in builders if w.distance_to(goal) < 14]
        if free and depots.ready and not barracks and self.can_afford(U.BARRACKS):
            await self.build(U.BARRACKS, near=site, build_worker=free[0], placement_step=4)
        elif free and barracks.ready and len(bunkers) < self.max_bunkers and self.can_afford(U.BUNKER):
            await self.build(U.BUNKER, near=spot, build_worker=free[0], max_distance=10)
        for rax in barracks.ready.idle:
            if self.can_afford(U.MARINE):
                rax.train(U.MARINE)
        if iteration % 8 == 0:
            for marine in marines:
                open_bunkers = [k for k in bunkers.ready if k.cargo_used < k.cargo_max]
                if open_bunkers:
                    marine.smart(min(open_bunkers, key=marine.distance_to))
                elif marine.is_idle:
                    marine.attack(spot)


class MainBunker(ProxyBunker):
    """The same with the Bunkers in the enemy main, in reach of the townhall."""

    in_main = True


PARTNERS = {
    "cannon": CannonRush,
    "proxy_gate": ProxyGate,
    "proxy_barracks": ProxyBarracks,
    "proxy_bunker": ProxyBunker,
    "main_bunker": MainBunker,
    "twelve_pool": TwelvePool,
    "worker_rush": WorkerRush,
}


def play(name: str, *, map_name: str, seed: int, micro: str, model: str | None,
         opening: str, limit: int, replay: str | None) -> dict:
    """One game against partner ``name``. An errored game is reported as such
    and never as a loss."""
    from sc2 import maps
    from sc2.main import run_game
    from sc2.player import Bot

    from evaluation.arena import _game_seconds, _instrumented_bot, classify_outcome, larger_ws_messages

    os.environ["MICRO_MODE"] = micro
    os.environ["OPENING"] = opening
    ours = _instrumented_bot(micro, model)
    partner = PARTNERS[name]()
    started = time.time()
    error = None
    try:
        with larger_ws_messages():
            run_game(
                maps.get(map_name),
                [Bot(Race.Terran, ours), Bot(partner.plays, partner, name=name)],
                realtime=False, random_seed=seed, game_time_limit=limit, save_replay_as=replay,
            )
    except Exception as exc:
        traceback.print_exc()
        error = f"{type(exc).__name__}: {exc}"
    won, problem = classify_outcome(
        requested_mode=micro, outcome=ours.eval_result, bot_exception=ours.eval_exception,
        bot_started=ours.eval_started, final_mode=ours.micro_mode,
        policy_loaded=ours.policy is not None,
    )
    return {
        "opponent": name, "map_name": map_name, "seed": seed, "opening": opening, "micro": micro,
        "won": won, "result": ours.eval_result, "error": problem, "post_game_error": error,
        "game_seconds": round(_game_seconds(ours), 1), "wall_seconds": round(time.time() - started, 1),
    }


def main(argv: list | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evaluation.sparring", description=__doc__.split("\n")[0])
    p.add_argument("--opponent", default=",".join(PARTNERS), help=f"of {', '.join(PARTNERS)}")
    p.add_argument("--map", default="AutomatonLE")
    p.add_argument("--games", type=int, default=1, help="per opponent")
    p.add_argument("--micro", choices=("rl", "scripted"), default="rl")
    p.add_argument("--model", default=None)
    p.add_argument("--opening", default="standard")
    p.add_argument("--limit", type=int, default=1200, help="game seconds; reaching it is a Tie")
    p.add_argument("--out", default=None, help="append one JSON line per game here")
    p.add_argument("--replays", default=None, help="directory to save replays in")
    args = p.parse_args(argv)
    names = [n.strip() for n in args.opponent.split(",") if n.strip()]
    unknown = [n for n in names if n not in PARTNERS]
    if unknown:
        p.error(f"unknown opponent {', '.join(unknown)}; pick from {', '.join(PARTNERS)}")
    if args.replays:
        Path(args.replays).mkdir(parents=True, exist_ok=True)
    for game in range(args.games):
        for name in names:
            replay = str(Path(args.replays).resolve() / f"{name}_{game}.SC2Replay") if args.replays else None
            row = play(name, map_name=args.map, seed=1000 + game, micro=args.micro,
                       model=args.model, opening=args.opening, limit=args.limit, replay=replay)
            print("SPARRING", json.dumps(row), flush=True)
            if args.out:
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
