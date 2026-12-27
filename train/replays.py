"""What Terran players did next, from replays, as examples for the strategy model.

    python -m train.replays pros.npz ~/replays/*.zip
    python -m train.strategy imitate a.npz b.npz pros.npz

A replay holds every unit's birth, death and owner, and each player's bank and
workers every ten seconds. That is enough to rebuild the ``MacroState`` our own
bot would have had, and so the very features the model reads in a game, without
starting the game. What the player saw of the enemy is not in it: the enemy as
it was half a minute earlier stands in for that.

A choice is read off what the player did after it. Where that is not clear, or
our bot could not have chosen, the head is left out (-1).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import multiprocessing
import zipfile
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from bot.macro.build_order import OPENINGS, MacroPlanner, MacroState
from bot.macro.scouting import THREATENING, EnemyView, Opening, VIKING_PREY_TECH, composition, read_opening
from bot.macro.strategy import (
    DECIDE_EVERY_SECONDS, FEATURES, HEADS, KEEP_ARMY_SECONDS, NOTHING_ELSE, RULES, features, legal,
)

LOOPS_PER_SECOND = 22.4
SEEN_LATE_SECONDS = 30.0
GROWTH_SECONDS = 60.0
FIGHT_SECONDS = 60.0
LAST_SECONDS = 1500.0
LEFT_OUT = -1
DROP_SHIPS = 2
DROP_MARINES = 24
"""What our own bot wants for one, and so when it has the choice (``bot/raider.py``)."""
RAID_RADIUS = 14.0

SUPPLY: dict[str, float] = {
    "Marine": 1, "Marauder": 2, "Reaper": 1, "Ghost": 2, "Hellion": 2, "HellionTank": 2, "WidowMine": 2,
    "SiegeTank": 3, "Cyclone": 3, "Thor": 6, "VikingFighter": 2, "Medivac": 2, "Liberator": 3, "Banshee": 3,
    "Raven": 2, "Battlecruiser": 6,
    "Zergling": .5, "Baneling": .5, "Roach": 2, "Ravager": 3, "Hydralisk": 2, "LurkerMP": 3, "Mutalisk": 2,
    "Corruptor": 2, "BroodLord": 4, "Infestor": 2, "SwarmHostMP": 3, "Viper": 3, "Ultralisk": 6, "Queen": 2,
    "Zealot": 2, "Stalker": 2, "Sentry": 2, "Adept": 2, "HighTemplar": 2, "DarkTemplar": 2, "Archon": 4,
    "Immortal": 4, "Colossus": 6, "Disruptor": 3, "Phoenix": 2, "VoidRay": 4, "Oracle": 3, "Tempest": 5,
    "Carrier": 6, "Mothership": 8,
}
VALUE = {
    "Marine": 50, "Marauder": 125, "Reaper": 100, "Ghost": 275, "Hellion": 100, "HellionTank": 100,
    "WidowMine": 100, "SiegeTank": 275, "Cyclone": 250, "Thor": 500,
}
"""Of what comes from a Barracks or a Factory: the choice between the two."""
FROM_FACTORY = frozenset({"Hellion", "HellionTank", "WidowMine", "SiegeTank", "Cyclone", "Thor"})
FLIERS = frozenset({"VikingFighter", "Medivac", "Liberator", "Banshee", "Raven", "Battlecruiser"})
TOWNHALLS = frozenset({"CommandCenter", "Nexus", "Hatchery"})
PRODUCTION = frozenset({"Barracks", "Gateway", "SpawningPool"})
GUNS = frozenset({"PhotonCannon", "SpineCrawler", "Bunker"})
CLOAK = frozenset({"DarkShrine", "LurkerDenMP", "DarkTemplar", "LurkerMP", "Banshee", "Ghost"})
RACES = {"Terr": "Terran", "Prot": "Protoss", "Zerg": "Zerg"}


@dataclass
class Unit:
    owner: int
    name: str
    born: float
    at: tuple[float, float]
    ready: float = math.inf
    died: float = math.inf


@dataclass
class Log:
    """One game, as far as we need it."""

    races: dict[int, str]
    winner: Optional[int]
    units: list[Unit] = field(default_factory=list)
    stats: dict[int, list[tuple[float, list[int]]]] = field(default_factory=lambda: {1: [], 2: []})
    upgrades: dict[int, dict[str, float]] = field(default_factory=lambda: {1: {}, 2: {}})
    fighting: list[tuple[float, Unit, tuple[float, float]]] = field(default_factory=list)
    """Units that dealt or took damage, and where."""

    def home(self, player: int) -> tuple[float, float]:
        return next(u.at for u in self.units if u.owner == player and u.born < 1 and u.name in TOWNHALLS)

    @property
    def end(self) -> float:
        return min(max(s[-1][0] for s in self.stats.values() if s), LAST_SECONDS)


# -- reading the file ---------------------------------------------------------


class _Reader:
    """The tracker events say of each value what type it is, so one small
    decoder reads every version of the game."""

    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def take(self, n: int) -> bytes:
        self.at += n
        if self.at > len(self.data):
            raise EOFError("replay ends in the middle of an event")
        return self.data[self.at - n:self.at]

    def integer(self) -> int:
        b = self.take(1)[0]
        negative, value, shift = b & 1, (b >> 1) & 0x3F, 6
        while b & 0x80:
            b = self.take(1)[0]
            value |= (b & 0x7F) << shift
            shift += 7
        return -value if negative else value

    def value(self):
        tag = self.take(1)[0]
        if tag == 0:
            return [self.value() for _ in range(self.integer())]
        if tag == 1:
            return self.take((self.integer() + 7) // 8)
        if tag == 2:
            return self.take(self.integer())
        if tag == 3:
            self.integer()
            return self.value()
        if tag == 4:
            return self.value() if self.take(1)[0] else None
        if tag == 5:
            return {self.integer(): self.value() for _ in range(self.integer())}
        if tag == 6:
            return self.take(1)[0]
        if tag in (7, 8):
            return int.from_bytes(self.take(4 * (tag - 6)), "little")
        if tag == 9:
            return self.integer()
        raise ValueError(f"unknown type tag {tag}")


def _hatches(name: str) -> bool:
    return name == "Larva" or name.endswith(("Egg", "Cocoon"))


def read_replay(raw: bytes) -> Optional[Log]:
    """The game in a replay file, or None if it is not one against one."""
    import mpyq

    archive = mpyq.MPQArchive(io.BytesIO(raw), listfile=False)
    players = json.loads(archive.read_file("replay.gamemetadata.json"))["Players"]
    if {p["PlayerID"] for p in players} != {1, 2}:
        return None
    log = Log(
        races={p["PlayerID"]: RACES.get(p["AssignedRace"], "") for p in players},
        winner=next((p["PlayerID"] for p in players if p.get("Result") == "Win"), None),
    )
    _follow(log, _events(archive.read_file("replay.tracker.events")))
    return log


def _events(data: bytes) -> Iterator[tuple[float, int, dict]]:
    reader, loop = _Reader(data), 0
    while reader.at < len(data):
        loop += reader.value()
        yield loop / LOOPS_PER_SECOND, reader.value(), reader.value()


def _follow(log: Log, events) -> None:
    alive: dict[int, Unit] = {}
    for t, kind, e in events:
        if kind == 0 and e[0] in log.stats:
            log.stats[e[0]].append((t, [e[1][i] for i in range(31)]))
        elif kind in (1, 6):  # born, or a building or warp-in begun
            unit = Unit(e[3], e[2].decode(), t, (e[5], e[6]), t if kind == 1 else math.inf)
            alive[e[0]] = unit
            log.units.append(unit)
        elif kind == 7 and e[0] in alive:
            alive[e[0]].ready = t
        elif kind == 4 and e[0] in alive and _hatches(alive[e[0]].name):
            alive[e[0]].name = e[2].decode()
        elif kind == 2 and e[0] in alive:
            alive.pop(e[0]).died = t
        elif kind == 5 and e[0] in log.upgrades:
            log.upgrades[e[0]].setdefault(e[1].decode(), t)
        elif kind == 8:
            index = e[0]
            for step, x, y in zip(e[1][::3], e[1][1::3], e[1][2::3]):
                index += step
                if index in alive and alive[index].name in SUPPLY:
                    # In map cells, like the places of birth and death.
                    log.fighting.append((t, alive[index], (x, y)))


def replays(path: Path) -> Iterator[bytes]:
    """Every replay in a folder or a zip, zips inside it too."""
    if path.is_dir():
        yield from (p.read_bytes() for p in sorted(path.rglob("*.SC2Replay")))
        return
    yield from _in_zip(path)


def _in_zip(file) -> Iterator[bytes]:
    with zipfile.ZipFile(file) as z:
        for i in z.infolist():
            name = i.filename.lower()
            if name.endswith(".zip"):
                yield from _in_zip(io.BytesIO(z.read(i)))
            elif name.endswith(".sc2replay"):
                yield z.read(i)


# -- one side of one game -----------------------------------------------------


class Side:
    """A Terran's game: the state at any time, and what they did next."""

    def __init__(self, log: Log, player: int):
        self.log, self.player = log, player
        self.race = log.races[3 - player]
        self.home, self.foe_home = log.home(player), log.home(3 - player)
        self.distance = math.dist(self.home, self.foe_home)
        self.mine = [u for u in log.units if u.owner == player]
        self.theirs = [u for u in log.units if u.owner == 3 - player]
        self.stats = log.stats[player]
        self._stat_times = [t for t, _ in self.stats]

    def progress(self, at: tuple[float, float]) -> float:
        """0 at our main, 1 at theirs."""
        dx, dy = self.foe_home[0] - self.home[0], self.foe_home[1] - self.home[1]
        return ((at[0] - self.home[0]) * dx + (at[1] - self.home[1]) * dy) / (dx * dx + dy * dy)

    def _built(self, t: float) -> Counter:
        return Counter(u.name for u in self.mine if u.ready <= t < u.died)

    def state(self, t: float) -> MacroState:
        stats = self.stats[max(0, bisect_right(self._stat_times, t) - 1)][1]
        have = self._built(t)
        begun = Counter(u.name for u in self.mine if u.born <= t < min(u.ready, u.died))
        seen = [u for u in self.theirs if u.born <= t - SEEN_LATE_SECONDS < u.died]
        army: Counter = Counter()
        for u in seen:
            if u.name in SUPPLY and u.name != "Queen":
                army[u.name.upper()] += SUPPLY[u.name]
        known = float(sum(army.values()))
        halls = [u.at for u in self.mine if u.name == "CommandCenter" and u.born <= t < u.died]
        near = lambda at, reach: any(math.dist(at, h) < reach for h in halls)
        hit = any(
            t - 15 < when <= t and u.owner != self.player and near(at, 18)
            for when, u, at in self.log.fighting
        )
        upgrades = {n for n, when in self.log.upgrades[self.player].items() if when <= t}
        level = lambda name: sum(f"{name}Level{i}" in upgrades for i in (1, 2, 3))
        proxies = [u for u in seen if u.name in PRODUCTION | GUNS and near(u.at, 30)] if t < 420 else []
        view = EnemyView(
            race=self.race, now=t, main_seen_seconds=max(0.0, t - 60), natural_seen_at=t,
            townhalls=sum(u.name in TOWNHALLS for u in seen),
            production=sum(u.name in PRODUCTION for u in seen),
            first_production_started=min((u.born for u in seen if u.name in PRODUCTION), default=math.inf),
            forge=any(u.name == "Forge" for u in seen), proxies=len(proxies),
            forward=sum(u.name in PRODUCTION and self.progress(u.at) < 0.45 for u in seen),
        )
        names = {u.name for u in seen}
        ground = sum(SUPPLY[n] * k for n, k in have.items() if n in SUPPLY and n not in FLIERS)
        return MacroState(
            minerals=stats[0], vespene=stats[1], workers=stats[4],
            supply_used=stats[29] // 4096, supply_cap=stats[30] // 4096,
            supply_left=max(0, (stats[30] - stats[29]) // 4096),
            ideal_workers=16 * have["CommandCenter"] + 3 * have["Refinery"],
            bases=have["CommandCenter"], bases_pending=begun["CommandCenter"], refineries=have["Refinery"],
            orbital_energy_charges=1,
            barracks=have["Barracks"], barracks_pending=begun["Barracks"],
            factories=have["Factory"], factories_pending=begun["Factory"],
            starports=have["Starport"], starports_pending=begun["Starport"],
            engineering_bays=have["EngineeringBay"], armories=have["Armory"], bunkers=have["Bunker"],
            marines=have["Marine"], marauders=have["Marauder"], medivacs=have["Medivac"],
            tanks=have["SiegeTank"], hellions=have["Hellion"] + have["HellionTank"], thors=have["Thor"],
            can_drop=have["Medivac"] >= DROP_SHIPS and have["Marine"] >= DROP_MARINES,
            vikings=have["VikingFighter"], ravens=have["Raven"], army_supply=float(ground),
            stimpack_done="Stimpack" in upgrades, combat_shield_done="ShieldWall" in upgrades,
            infantry_weapons_level=level("TerranInfantryWeapons"),
            infantry_armor_level=level("TerranInfantryArmors"),
            vehicle_weapons_level=level("TerranVehicleWeapons"),
            enemy_army_supply_seen=known, enemy_army_supply_known=known,
            enemy_army_unseen_seconds=SEEN_LATE_SECONDS, enemy_composition=composition(army),
            enemy_viking_tech=any(n.upper() in VIKING_PREY_TECH for n in names),
            cloak_tech_seen=bool(names & CLOAK), enemy_opening=read_opening(view),
            enemy_in_our_base=hit, base_threat_supply=5.0 if hit else 0.0, proxies=len(proxies),
            army_value_lost=float(stats[17] + stats[20]), value_killed=float(sum(stats[23:29])),
            game_seconds=t,
        )

    def _started(self, name: str, t: float, seconds: float) -> bool:
        return any(u.name == name and t < u.born <= t + seconds for u in self.mine)

    def army(self, t: float) -> Optional[str]:
        """What the army is made of from ``t`` on, as our bot names it."""
        made = Counter()
        for u in self.mine:
            if u.name in VALUE and t < u.born <= t + KEEP_ARMY_SECONDS:
                made[u.name] += VALUE[u.name]
        total = sum(made.values())
        if total < 500:
            return None
        if sum(v for n, v in made.items() if n in FROM_FACTORY) > 0.6 * total:
            return "mech"
        return "tanks" if made["SiegeTank"] >= 2 * VALUE["SiegeTank"] else "standard"

    def growth(self, t: float) -> Optional[str]:
        if self._started("CommandCenter", t, GROWTH_SECONDS):
            return "expand"
        if self._started("Barracks", t, GROWTH_SECONDS):
            return "barracks"
        if self._started("Factory", t, GROWTH_SECONDS) or self._started("Starport", t, GROWTH_SECONDS):
            return None  # production too, but not a choice our bot has
        return "army"

    def stance(self, t: float) -> Optional[str]:
        """Attacking is most of the army fighting on the far side of the map."""
        army = sum(SUPPLY[u.name] for u in self.mine if u.name in SUPPLY and u.ready <= t < u.died)
        far = {
            id(u): SUPPLY[u.name] for when, u, at in self.log.fighting
            if t < when <= t + FIGHT_SECONDS and u.owner == self.player and self.progress(at) > 0.55
        }
        if army < 6:
            return None
        if sum(far.values()) >= 0.4 * army:
            return "attack"
        return "hold" if sum(far.values()) <= 0.1 * army else None  # a raid is neither

    def trick(self, t: float) -> str:
        """A drop: a small part of the infantry at work next to an enemy base,
        however the rest of the army is busy."""
        halls = [u.at for u in self.theirs if u.name in TOWNHALLS and u.ready <= t + FIGHT_SECONDS and u.died > t]
        foot = sum(SUPPLY[u.name] for u in self.mine if u.name in ("Marine", "Marauder") and u.ready <= t < u.died)
        there: dict[int, float] = {}
        for when, u, at in self.log.fighting:
            if (
                t < when <= t + FIGHT_SECONDS and u.owner == self.player and u.name in ("Marine", "Marauder")
                and any(math.dist(at, h) < RAID_RADIUS for h in halls)
            ):
                there[id(u)] = SUPPLY[u.name]
        return "drop" if 4 <= sum(there.values()) <= 0.4 * foot else RULES

    def air(self, t: float) -> str:
        fleet = max(
            sum(u.name == "VikingFighter" and u.ready <= at < u.died for u in self.mine)
            for at in (t + 50, t + 100, t + 150)
        )
        return "fleet" if fleet > 5 else "vikings" if fleet else "none"

    def examples(self) -> dict[str, np.ndarray]:
        """One row at the start, which teaches nothing but shows the model
        where the game begins, and one at each of our bot's decisions."""
        planner = MacroPlanner(OPENINGS["standard"])
        start = MacroState(minerals=50, workers=12, supply_used=12, bases=1)
        rows = [(
            0.0, features(start, planner, self.race, self.distance, start=True),
            np.concatenate(legal(start, planner, start=True, decides=True)), [LEFT_OUT] * len(HEADS),
        )]
        plan = "standard"
        for t in np.arange(DECIDE_EVERY_SECONDS, self.log.end - GROWTH_SECONDS, DECIDE_EVERY_SECONDS):
            t = float(t)
            s = self.state(t)
            if s.bases == 0:
                break
            # What the player is doing now, from what is over by now. The last
            # choice will not do: it was read off what came after it, part of
            # which is still ahead, and the model would be shown the answer.
            plan = self.army(t - KEEP_ARMY_SECONDS) or plan
            planner.cfg = OPENINGS[plan]
            planner.attacking = self.stance(t - FIGHT_SECONDS) == "attack"
            planner.rush_active = s.enemy_opening in THREATENING and t < 300
            did = {"growth": self.growth(t), "stance": self.stance(t), "army": self.army(t),
                   "trick": self.trick(t), "air": self.air(t)}
            masks = legal(s, planner, start=False, decides=True)
            choice = []
            for (head, options), mask in zip(HEADS.items(), masks):
                i = options.index(did[head]) if did.get(head) else LEFT_OUT
                told = i > 0 or (i == 0 and head in NOTHING_ELSE)
                choice.append(i if told and mask[i] and mask.sum() > 1 else LEFT_OUT)
            rows.append((t, features(s, planner, self.race, self.distance), np.concatenate(masks), choice))
        times, x, masks, choice = zip(*rows)
        return {
            "t": np.array(times, "f4"), "x": np.array(x, "f4"), "masks": np.array(masks),
            "choice": np.array(choice, "i1"), "won": np.full(len(rows), self.log.winner == self.player),
        }


def one_replay(raw: bytes) -> list[dict[str, np.ndarray]] | str:
    try:
        log = read_replay(raw)
        if log is None or log.winner is None or log.end < 240:
            return []
        return [Side(log, p).examples() for p in (1, 2) if log.races[p] == "Terran" and log.races[3 - p]]
    except Exception as error:  # a damaged file must not end the run
        return f"{type(error).__name__}: {error}"[:80]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("replays", type=Path, nargs="+", help="zips or folders")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    sides, wrong = [], Counter()
    with multiprocessing.Pool(args.jobs) as pool:
        for path in args.replays:
            for result in pool.imap(one_replay, replays(path), chunksize=4):
                if isinstance(result, str):
                    wrong[result] += 1
                else:
                    sides += result
    if not sides:
        raise SystemExit(f"no Terran games: {dict(wrong)}")
    joined = {k: np.concatenate([s[k] for s in sides]) for k in sides[0]}
    game = np.repeat(np.arange(len(sides)), [len(s["t"]) for s in sides])
    np.savez_compressed(args.out, game=game, features=np.array(FEATURES), **joined)
    print(f"{len(sides)} Terran sides, {len(game)} decisions, unreadable: {dict(wrong)}")
    for i, (head, options) in enumerate(HEADS.items()):
        picked = Counter(int(c) for c in joined["choice"][:, i] if c != LEFT_OUT)
        if picked:
            total = sum(picked.values())
            print(f"{head:8} {total:7}  " + ", ".join(f"{options[c]} {n / total:.0%}" for c, n in sorted(picked.items())))


if __name__ == "__main__":
    main()
