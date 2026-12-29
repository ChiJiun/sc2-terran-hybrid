"""What the enemy is up to, read from what the scout has seen.

The planner reacts to an attack only once it is on our doorstep, and by then it
is too late to have built anything against it: in the measured losses to an
early attack the first enemies arrived before the first Marine did. The signs
are there a minute or two earlier, in the enemy's main: too much production and
no expansion, or no production at all because it is being built next to us.

Pure: counts and times in, a verdict out, no ``sc2`` import. Unit and building
types are named by strings, the ``UnitTypeId`` names.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Mapping, Sequence


class Opening(Enum):
    """The enemy's opening, as far as we can tell."""

    UNKNOWN = auto()
    ECONOMIC = auto()
    """Expanding: no large attack is possible for a while."""
    RUSH = auto()
    """Everything into an early attack from its own base."""
    PROXY = auto()
    """Building next to us: Cannons, Barracks, Bunkers, Gateways."""


THREATENING = frozenset({Opening.RUSH, Opening.PROXY})

TOWNHALLS = frozenset(
    {
        "HATCHERY", "LAIR", "HIVE", "NEXUS",
        "COMMANDCENTER", "COMMANDCENTERFLYING",
        "ORBITALCOMMAND", "ORBITALCOMMANDFLYING", "PLANETARYFORTRESS",
    }
)
PRODUCTION = frozenset({"BARRACKS", "GATEWAY", "WARPGATE", "SPAWNINGPOOL"})
"""The buildings an early attack comes out of."""

BUILD_SECONDS: Mapping[str, float] = {
    "SPAWNINGPOOL": 46.0, "BARRACKS": 46.0, "GATEWAY": 46.0,
}

NOT_AN_ATTACK = frozenset(
    {
        "REFINERY", "REFINERYRICH", "ASSIMILATOR", "ASSIMILATORRICH",
        "EXTRACTOR", "EXTRACTORRICH",
        "CREEPTUMOR", "CREEPTUMORBURROWED", "CREEPTUMORQUEEN",
        "BARRACKSFLYING", "FACTORYFLYING", "STARPORTFLYING", "AUTOTURRET",
    }
)
"""Enemy buildings that may stand near our base without being a proxy."""

GUNS = frozenset({"PHOTONCANNON", "SPINECRAWLER", "BUNKER", "PLANETARYFORTRESS"})
"""Buildings that make a position next to our base costly to walk into."""

STORMABLE = frozenset({"PHOTONCANNON"})
"""Finished guns that SCVs can bring down for a fair price. Not a Bunker: with
three Marines inside it kills SCVs as fast as they arrive."""


@dataclass
class EnemyView:
    """What has been seen of the enemy so far. Counts are "ever seen, not known
    to be dead", and include buildings under construction."""

    race: str = ""
    now: float = 0.0
    main_seen_seconds: float = 0.0
    """How long one of our units has been inside the enemy main in total."""
    natural_seen_at: float = -1.0
    """When we last had sight of the enemy's natural expansion; -1 for never."""
    townhalls: int = 0
    production: int = 0
    first_production_started: float = math.inf
    forge: bool = False
    proxies: int = 0
    """Enemy buildings standing near one of our bases."""
    forward: int = 0
    """Production nearer to our start than to theirs, however far from both."""


@dataclass
class ReadConfig:
    pool_rush_started: float = 32.0
    """A Spawning Pool begun before this was paid for by skipping Drones and
    the Hatchery; the ordinary one starts around 0:45."""

    zerg_natural_by: float = 80.0
    natural_by: float = 105.0
    """An economic opening has its second base under construction by now."""

    look_seconds: float = 14.0
    """This long inside the main is enough to have seen what is in it."""

    production_by: float = 75.0
    """A Barracks or Gateway has been started by now, somewhere."""

    three_production_by: float = 170.0
    proxy_until: float = 420.0


def read_opening(v: EnemyView, cfg: ReadConfig | None = None) -> Opening:
    """The enemy's opening, judged from ``v``. Says ``UNKNOWN`` rather than
    guess: a wrong alarm costs an expansion delayed by a minute or more."""
    cfg = cfg or ReadConfig()
    if (v.proxies or v.forward) and v.now < cfg.proxy_until:
        return Opening.PROXY

    if v.race == "Zerg":
        if v.first_production_started < cfg.pool_rush_started:
            return Opening.RUSH
        if v.townhalls >= 2:
            return Opening.ECONOMIC
        if v.production >= 1 and v.natural_seen_at >= cfg.zerg_natural_by:
            return Opening.RUSH
        return Opening.UNKNOWN

    if v.townhalls >= 2:
        return Opening.ECONOMIC
    if v.production >= 3 and v.now < cfg.three_production_by:
        return Opening.RUSH
    if v.production >= 2 and v.natural_seen_at >= cfg.natural_by:
        return Opening.RUSH
    if v.production == 0 and v.townhalls >= 1 and v.main_seen_seconds >= cfg.look_seconds:
        # An empty main this late: the money went somewhere we have not looked.
        # A Forge on its own is the start of a Cannon rush.
        if v.forge or v.now >= cfg.production_by:
            return Opening.PROXY
    return Opening.UNKNOWN


# ----------------------------------------------------------------------
# composition
# ----------------------------------------------------------------------

ARMORED = frozenset(
    {
        "ROACH", "RAVAGER", "ULTRALISK", "SWARMHOSTMP", "LURKERMP", "INFESTOR",
        "STALKER", "IMMORTAL", "COLOSSUS", "DISRUPTOR",
        "MARAUDER", "SIEGETANK", "SIEGETANKSIEGED", "THOR", "THORAP", "CYCLONE",
        "WARHOUND", "WIDOWMINE",
    }
)
"""Ground units Marauders are good against."""

AIR = frozenset(
    {
        "MUTALISK", "CORRUPTOR", "BROODLORD", "VIPER",
        "VOIDRAY", "ORACLE", "PHOENIX", "CARRIER", "TEMPEST", "MOTHERSHIP",
        "BANSHEE", "BATTLECRUISER", "LIBERATOR", "LIBERATORAG", "VIKINGFIGHTER",
    }
)
"""Units only Marines can shoot at."""

VIKING_PREY = frozenset(
    {
        "CARRIER", "TEMPEST", "MOTHERSHIP", "VOIDRAY", "COLOSSUS",
        "BATTLECRUISER", "LIBERATOR", "LIBERATORAG", "BROODLORD",
        "VIKINGFIGHTER", "BANSHEE", "MEDIVAC",
    }
)
"""Big, slow, and best fought by Vikings, from further than infantry reaches."""

VIKING_PREY_TECH = frozenset({"ROBOTICSBAY", "FLEETBEACON", "GREATERSPIRE", "FUSIONCORE"})
"""Buildings that mean some of those are coming. A Robotics Bay stands a minute
before the first Colossus, which is what a Viking takes to be built."""


@dataclass(frozen=True)
class Composition:
    """Supply of the enemy army we know of, by what it takes to fight it."""

    armored: float = 0.0
    air: float = 0.0
    other: float = 0.0
    viking_prey: float = 0.0  # also counted in one of the three above

    @property
    def total(self) -> float:
        return self.armored + self.air + self.other


def composition(units: Mapping[str, float]) -> Composition:
    """Sort known enemy supply per unit type name into a ``Composition``."""
    armored = sum(s for n, s in units.items() if n in ARMORED)
    air = sum(s for n, s in units.items() if n in AIR)
    prey = sum(s for n, s in units.items() if n in VIKING_PREY)
    return Composition(armored, air, sum(units.values()) - armored - air, prey)


def marauder_share(c: Composition, base: float, *, low: float = 0.12, high: float = 0.5,
                   enough: float = 8.0) -> float:
    """Fraction of our infantry that should be Marauders against ``c``.

    ``base`` until ``enough`` enemy supply has been seen to judge by. Then more
    of them the more armoured the enemy is, and few against an air force, which
    they cannot shoot.
    """
    if c.total < enough:
        return base
    return low + (high - low) * c.armored / c.total


# ----------------------------------------------------------------------
# where to look
# ----------------------------------------------------------------------


def ring(centre: tuple[float, float], radius: float, start: tuple[float, float],
         points: int = 8) -> list[tuple[float, float]]:
    """Waypoints around ``centre``, beginning on the side facing ``start``."""
    a0 = math.atan2(start[1] - centre[1], start[0] - centre[0])
    return [
        (centre[0] + radius * math.cos(a0 + 2 * math.pi * k / points),
         centre[1] + radius * math.sin(a0 + 2 * math.pi * k / points))
        for k in range(points)
    ]


class Route:
    """Walks one unit along waypoints. ``limit`` seconds are allowed per leg, so
    a point it cannot reach does not hold it up for ever."""

    def __init__(self, points: Sequence[tuple[float, float]], *, arrive: float = 3.0,
                 limit: float = 7.0, first_limit: float = 90.0):
        self.points = list(points)
        self.arrive = arrive
        self.limit = limit
        self.first_limit = first_limit
        self._index = 0
        self._since: float | None = None

    @property
    def index(self) -> int:
        return self._index

    def next(self, at: tuple[float, float], now: float) -> tuple[float, float] | None:
        """The point to walk to from ``at``, or None once the route is done."""
        if self._since is None:
            self._since = now
        while self._index < len(self.points):
            x, y = self.points[self._index]
            allowed = self.first_limit if self._index == 0 else self.limit
            if math.hypot(x - at[0], y - at[1]) > self.arrive and now - self._since < allowed:
                return x, y
            self._index += 1
            self._since = now
        return None


# ----------------------------------------------------------------------
# memory
# ----------------------------------------------------------------------

PROXY_RADIUS = 40.0
"""An enemy building this close to our start is there to attack us, provided it
is also nearer to us than to the enemy."""


@dataclass(frozen=True)
class Sighting:
    """One enemy building, as seen. Known by where it stands: the game gives a
    building another tag once it is only remembered."""

    name: str
    x: float
    y: float
    progress: float = 1.0


def _place(x: float, y: float) -> tuple[int, int]:
    return round(2 * x), round(2 * y)


POWER_RADIUS = 6.6
"""How far a finished Pylon powers what the Protoss build, plus rounding."""

NEEDS_POWER = frozenset({"PHOTONCANNON", "SHIELDBATTERY"})


def _pylons_near(gun: Sighting, buildings: Sequence[Sighting]) -> list[Sighting]:
    return [
        p for p in buildings
        if p.name == "PYLON" and math.hypot(p.x - gun.x, p.y - gun.y) <= POWER_RADIUS
    ]


def _powering(gun: Sighting, proxies: Sequence[Sighting]) -> list[Sighting]:
    return [p for p in _pylons_near(gun, proxies) if p.progress >= 1.0]


def armed(proxies: Sequence[Sighting], lost: Sequence[Sighting] = ()) -> list[Sighting]:
    """The guns next to us that can shoot now: finished, and powered.

    A gun is only taken for unpowered when we know why: its Pylon is not
    finished, or is among the ``lost`` ones. With no Pylon ever seen near it,
    it stands on one we have not found, and it shoots.
    """
    return [
        g for g in proxies
        if g.name in GUNS and g.progress >= 1.0
        and (
            g.name not in NEEDS_POWER
            or _powering(g, proxies)
            or not (_pylons_near(g, proxies) or _pylons_near(g, lost))
        )
    ]


GUN_REACH = 8.5
"""How near a gun an SCV can work without being shot: range seven, plus the
bodies of both."""


def under_fire(x: float, y: float, guns: Sequence[Sighting], margin: float = 0.0) -> bool:
    return any(math.hypot(g.x - x, g.y - y) <= GUN_REACH + margin for g in guns)


def uncovered(proxies: Sequence[Sighting], guns: Sequence[Sighting]) -> list[Sighting]:
    """The buildings next to us that can be torn down without being shot at.
    One gun that is up does not make those going up elsewhere any harder."""
    return [p for p in proxies if not under_fire(p.x, p.y, guns)]


def clear_spot(
    wanted: tuple[float, float], centre: tuple[float, float], guns: Sequence[Sighting],
    margin: float = 1.5,
) -> tuple[float, float]:
    """``wanted``, or when a gun reaches it the nearest place around ``centre``
    that none does. Units waiting under a gun die one by one."""
    if not under_fire(*wanted, guns, margin):
        return wanted
    ring = [
        (centre[0] + r * math.cos(a * math.pi / 12), centre[1] + r * math.sin(a * math.pi / 12))
        for r in (5.0, 8.0) for a in range(24)
    ]
    clear = [p for p in ring if not under_fire(*p, guns, margin)]
    if clear:
        return min(clear, key=lambda p: math.dist(p, wanted))
    return max(ring, key=lambda p: min(math.hypot(g.x - p[0], g.y - p[1]) for g in guns))


def first_target(
    proxies: Sequence[Sighting], home: tuple[float, float], current: Sighting | None = None,
    lost: Sequence[Sighting] = (),
) -> Sighting | None:
    """The enemy building next to us to tear down first.

    A finished Pylon that alone powers two guns or more goes first: it costs
    about as much work as one of them and stops them all. Then the guns that
    shoot, the guns nearest to being finished, the Pylons, and the rest.
    ``current`` is what the SCVs are hitting now. They stay on it, unless
    something they could not know about when they started is worth more: half
    the work put into two buildings kills neither.
    """
    if not proxies:
        return None

    def near(p: Sighting) -> float:
        return math.hypot(p.x - home[0], p.y - home[1])

    guns = [p for p in proxies if p.name in GUNS]
    only: dict[tuple[float, float], int] = {}
    for gun in guns:
        source = _powering(gun, proxies) if gun.name in NEEDS_POWER else []
        if len(source) == 1:
            spot = (source[0].x, source[0].y)
            only[spot] = only.get(spot, 0) + 1
    keys = [p for p in proxies if only.get((p.x, p.y), 0) >= 2]
    shooting = armed(proxies, lost)
    if current is not None:
        same = next((p for p in proxies if _place(p.x, p.y) == _place(current.x, current.y)
                     and p.name == current.name), None)
        if same is not None:
            harmless = not shooting and (same.name == "PYLON" or same.name in GUNS)
            if same in keys or (not keys and (same in shooting or harmless)):
                return same
    if keys:
        return max(keys, key=lambda p: (only[(p.x, p.y)], -near(p)))
    if shooting:
        return min(shooting, key=near)
    growing = [g for g in guns if g.progress < 1.0]
    if growing:
        return max(growing, key=lambda g: (g.progress, -near(g)))
    pylons = [p for p in proxies if p.name == "PYLON"]
    if pylons:
        return max(pylons, key=lambda p: (p.progress, -near(p)))
    return min(proxies, key=near)


def tear_down_order(
    going_up: Sequence[Sighting], home: tuple[float, float], current: Sighting | None = None,
    lost: Sequence[Sighting] = (),
) -> list[Sighting]:
    """All of ``going_up``, the one to tear down first in front."""
    left, order = list(going_up), []
    while left:
        first = first_target(left, home, current, lost)
        order.append(first)
        left.remove(first)
        current = None
    return order


def share_out(
    workers: Mapping[int, tuple[float, float]], targets: Sequence[tuple[float, float]], each: int,
) -> dict[int, int]:
    """Which target every worker goes for, as an index into ``targets``.

    The first target gets the ``each`` workers nearest to it, the next one the
    nearest of those left, and what is over helps with the first. Sending all
    of them from one building to the next, across the base, is how the guns of
    a person building in two places got finished.
    """
    free, plan = dict(workers), {}
    for i, target in enumerate(targets):
        for tag in sorted(free, key=lambda t: math.dist(free[t], target))[:each]:
            plan[tag] = i
            del free[tag]
    plan.update(dict.fromkeys(free, 0))
    return plan


SCV_DAMAGE_PER_SECOND = 3.7
"""Against a Protoss building, measured over whole fights."""


def nearly_down(health: float, scvs: int, within: float = 6.0) -> bool:
    """Worth finishing under fire? Half the SCVs die on the way out anyway, and
    a Pylon that falls takes the guns around it out of the fight."""
    return scvs >= 4 and health <= scvs * SCV_DAMAGE_PER_SECOND * within


PROXY_FADES_SECONDS = 60.0
"""A building next to us that nobody has seen for this long no longer holds the
SCVs and the army back. It may be gone, and waiting for it is what the enemy
gets out of one they never finish."""


class EnemyMemory:
    """Remembers the enemy buildings seen, and what that says about the opening."""

    def __init__(self, home: tuple[float, float], enemy: tuple[float, float]):
        self.home = home
        self.enemy = enemy
        self._buildings: dict[tuple[int, int], Sighting] = {}
        self._seen_at: dict[tuple[int, int], float] = {}
        self.lost_pylons: list[Sighting] = []
        self._main_seen = 0.0
        self._natural_seen_at = -1.0
        self._production_started = math.inf
        self._last: float | None = None

    def observe(self, now: float, buildings: Sequence[Sighting], *,
                sees_main: bool, sees_natural: bool) -> None:
        dt = now - self._last if self._last is not None else 0.0
        self._last = now
        if sees_main:
            self._main_seen += dt
        if sees_natural:
            self._natural_seen_at = now
        for b in buildings:
            self._buildings[_place(b.x, b.y)] = b
            self._seen_at[_place(b.x, b.y)] = now
            if b.name in PRODUCTION and b.progress > 0.0:
                started = now - b.progress * BUILD_SECONDS.get(b.name, 46.0)
                if b.progress >= 1.0:
                    # Finished some time ago: this is only an upper bound.
                    started = min(started, now - BUILD_SECONDS.get(b.name, 46.0))
                self._production_started = min(self._production_started, started)

    def forget(self, x: float, y: float) -> None:
        gone = self._buildings.pop(_place(x, y), None)
        if gone is not None and gone.name == "PYLON":
            self.lost_pylons.append(gone)

    def has_any(self, names: frozenset[str]) -> bool:
        return any(b.name in names for b in self._buildings.values())

    def is_proxy(self, b: Sighting) -> bool:
        if b.name in NOT_AN_ATTACK or b.name in TOWNHALLS:
            return False
        ours = math.hypot(b.x - self.home[0], b.y - self.home[1])
        return ours < PROXY_RADIUS and self._on_our_side(b)

    def _on_our_side(self, b: Sighting) -> bool:
        ours = math.hypot(b.x - self.home[0], b.y - self.home[1])
        return ours < math.hypot(b.x - self.enemy[0], b.y - self.enemy[1])

    def on_our_side(self) -> list[Sighting]:
        return [b for b in self._buildings.values() if self._on_our_side(b)]

    def proxies(self) -> list[Sighting]:
        """Those next to us, as far as they were seen lately."""
        now = self._last or 0.0
        return [
            b for place, b in self._buildings.items()
            if self.is_proxy(b) and now - self._seen_at[place] <= PROXY_FADES_SECONDS
        ]

    def view(self, race: str, now: float) -> EnemyView:
        names = [b.name for b in self._buildings.values()]
        return EnemyView(
            race=race,
            now=now,
            main_seen_seconds=self._main_seen,
            natural_seen_at=self._natural_seen_at,
            townhalls=sum(n in TOWNHALLS for n in names),
            production=sum(n in PRODUCTION for n in names),
            first_production_started=self._production_started,
            forge="FORGE" in names,
            proxies=len(self.proxies()),
            forward=sum(b.name in PRODUCTION and self._on_our_side(b) for b in self._buildings.values()),
        )
