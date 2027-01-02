"""Where the army goes when it is not in a fight.

Micro (``bot/micro``) decides what a unit does *inside* an engagement. This
module decides everything around it: which units are in an engagement at all,
whether the main body should wait for stragglers, how reinforcements reach the
front, and where to look once the enemy's known buildings are gone.

It exists because the baseline lost armies to three mechanical faults rather
than to bad fights: every new Marine walked across the map alone to join an
attack, the army arrived strung out in a line, and after razing the enemy main
it stood on the rubble while the other bases lived (a draw on the clock).

Pure: positions in, decisions out, no ``sc2`` import. Coordinates are numpy
arrays of shape ``(n, 2)``.
"""

from __future__ import annotations

import math
from enum import IntEnum
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

FIGHT_RADIUS = 12.0
"""A unit with an enemy this close is handed to micro."""

ENEMY_RADIUS = 14.0
"""Enemies this close to any fighting unit are the ones micro sees. Slightly
larger than ``FIGHT_RADIUS`` so a unit on the edge still sees what it is
walking into."""


def as_xy(points: Sequence[tuple[float, float]]) -> np.ndarray:
    return np.asarray(points, dtype=np.float64).reshape(-1, 2)


def engaged_masks(
    own_xy: np.ndarray,
    enemy_xy: np.ndarray,
    *,
    fight_radius: float = FIGHT_RADIUS,
    enemy_radius: float = ENEMY_RADIUS,
) -> tuple[np.ndarray, np.ndarray]:
    """Which of our units are in a fight, and which enemies they are fighting.

    Returns boolean masks over ``own_xy`` and ``enemy_xy``. Units far from any
    enemy are left to march, so reinforcements at home are not dragged into
    the micro of a fight on the other side of the map.
    """
    own_mask = np.zeros(len(own_xy), dtype=bool)
    enemy_mask = np.zeros(len(enemy_xy), dtype=bool)
    if len(own_xy) == 0 or len(enemy_xy) == 0:
        return own_mask, enemy_mask
    delta = own_xy[:, None, :] - enemy_xy[None, :, :]
    dist = np.hypot(delta[..., 0], delta[..., 1])
    own_mask = dist.min(axis=1) < fight_radius
    if own_mask.any():
        enemy_mask = dist[own_mask].min(axis=0) < enemy_radius
    return own_mask, enemy_mask


def centre_and_spread(xy: np.ndarray) -> tuple[tuple[float, float], float]:
    """Centroid, and how strung out the group is around it.

    Spread is the 75th-percentile distance to the centroid rather than the
    maximum, so one lost Marine does not make a tight army look scattered.
    """
    if len(xy) == 0:
        return (0.0, 0.0), 0.0
    cx, cy = float(xy[:, 0].mean()), float(xy[:, 1].mean())
    d = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
    return (cx, cy), float(np.percentile(d, 75))


def support_point(
    xy: np.ndarray,
    fighting: np.ndarray,
    home: tuple[float, float],
    standoff: float = 3.0,
) -> tuple[float, float]:
    """Where healers belong: just behind the fight if there is one, otherwise
    with the bulk of the army; at ``home`` when there is no army.

    The bulk is the per-axis median, not the mean: with half the army at home
    and half at the enemy base the mean is an empty spot in the middle of the
    map, and a Medivac sent there heals nobody.
    """
    if len(xy) == 0:
        return (float(home[0]), float(home[1]))
    if fighting.any():
        cx, cy = float(xy[fighting, 0].mean()), float(xy[fighting, 1].mean())
    else:
        cx, cy = float(np.median(xy[:, 0])), float(np.median(xy[:, 1]))
        return (cx, cy)
    dx, dy = home[0] - cx, home[1] - cy
    d = float(np.hypot(dx, dy))
    if d > standoff:
        cx, cy = cx + dx / d * standoff, cy + dy / d * standoff
    return (cx, cy)


TANK_LEAD = 5.0
"""How far ahead of the Tanks the rest of the army walks."""


def ahead_of_tanks(
    tanks: np.ndarray, goal: tuple[float, float], lead: float = TANK_LEAD
) -> tuple[float, float]:
    """Where the rest of the army goes while the Tanks are on their way to
    ``goal``: a little in front of them, so that both arrive together."""
    if not len(tanks):
        return goal
    x, y = (float(v) for v in np.median(tanks, axis=0))
    way = _dist((x, y), goal)
    if way <= lead:
        return goal
    return x + (goal[0] - x) * lead / way, y + (goal[1] - y) * lead / way


class Regroup:
    """Should the main body stop and gather before moving on?

    Hysteresis between two spreads: start gathering when the army is strung
    out, and keep gathering until it is properly tight, so it does not flicker
    between marching and gathering at a single threshold.
    """

    def __init__(self, start: float = 13.0, stop: float = 7.0, max_seconds: float = 12.0):
        self.start = start
        self.stop = stop
        self.max_seconds = max_seconds
        self.active = False
        self._since = 0.0
        self._rest_until = 0.0

    def reset(self) -> None:
        self.active = False
        self._rest_until = 0.0

    def update(self, spread: float, now: float) -> bool:
        if self.active:
            if spread <= self.stop:
                self.active = False
            elif now - self._since >= self.max_seconds:
                # A unit stuck behind a building must not hold the army
                # forever: give up, and march for as long as was spent waiting
                # before trying again.
                self.active = False
                self._rest_until = now + self.max_seconds
        elif spread >= self.start and now >= self._rest_until:
            self.active = True
            self._since = now
        return self.active


class Role(IntEnum):
    MAIN = 0  # with the main body: goes where the stance says
    CONVOY = 1  # a batch of reinforcements on its way to the main body
    HOLD = 2  # waiting at the rally point for enough company to travel


class Squads:
    """Splits the army into a main body and reinforcements while attacking.

    New units do not walk to the front one at a time, where each is picked off
    alone. They wait at the rally point until ``batch`` of them have gathered,
    travel together, and merge when they arrive.
    """

    def __init__(self, join_radius: float = 12.0, batch: int = 6):
        self.join_radius = join_radius
        self.batch = batch
        self.main: set[int] = set()
        self.convoy_moving = False
        self.whole_convoys = False
        """Who is built after a convoy has left waits for the next one, instead
        of walking after it alone."""
        self.convoy: set[int] = set()

    def reset(self) -> None:
        self.main.clear()
        self.convoy.clear()
        self.convoy_moving = False

    def update(
        self, tags: Sequence[int], xy: np.ndarray, *, attacking: bool
    ) -> tuple[list[Role], Optional[tuple[float, float]]]:
        """Role of every unit, and the centre of the main body (None if empty)."""
        n = len(tags)
        if n == 0:
            self.reset()
            return [], None
        if not attacking:
            # Defending or gathering: one army, one destination.
            self.reset()
            centre, _ = centre_and_spread(xy)
            return [Role.MAIN] * n, centre

        in_main = np.fromiter((t in self.main for t in tags), dtype=bool, count=n)
        if not in_main.any():
            # A new attack (or the last main body died): everyone we have now
            # is the main body.
            in_main[:] = True
            self.convoy_moving = False
        centre, _ = centre_and_spread(xy[in_main])

        outside = ~in_main
        if outside.any():
            d = np.hypot(xy[:, 0] - centre[0], xy[:, 1] - centre[1])
            in_main |= outside & (d < self.join_radius)
            outside = ~in_main

        self.main = {t for t, m in zip(tags, in_main) if m}
        if self.whole_convoys:
            out = {t for t, o in zip(tags, outside) if o}
            self.convoy &= out
            if len(out) - len(self.convoy) >= max(self.batch, n // 6):
                self.convoy = out
            self.convoy_moving = bool(self.convoy)
            return [
                Role.MAIN if m else Role.CONVOY if t in self.convoy else Role.HOLD
                for t, m in zip(tags, in_main)
            ], centre
        waiting = int(outside.sum())
        if waiting == 0:
            self.convoy_moving = False
        elif waiting >= self.batch:
            self.convoy_moving = True
        other = Role.CONVOY if self.convoy_moving else Role.HOLD
        return [Role.MAIN if m else other for m in in_main], centre


GUN_COVER = 14.0
"""A building this close to a dug-in Siege Tank is defended by it."""

GUN_DETOUR = 15.0
"""How much further the army walks to attack where one Siege Tank less waits."""


MOP_UP_SUPPLY = 60.0
MOP_UP_SHARE = 0.1
"""An army this big against a known enemy army this much smaller only has to
clear up."""


class Guns:
    """Remembers where enemy Siege Tanks dug in. They shoot from further than
    our units see, so the only ones worth knowing are mostly out of sight."""

    def __init__(self, forget_after: float = 90.0):
        self.forget_after = forget_after
        self._seen: dict[int, tuple[float, float, float]] = {}

    def update(self, dug_in, moving: Sequence[int], visible, now: float) -> None:
        """``dug_in``: ``(tag, x, y)`` of those in sight; ``moving``: tags of
        Tanks in sight that are not dug in; ``visible(x, y)``: is it in sight?"""
        for tag, x, y in dug_in:
            self._seen[tag] = (x, y, now)
        for tag, (x, y, seen) in list(self._seen.items()):
            if tag in moving or now - seen > self.forget_after or (seen < now and visible(x, y)):
                del self._seen[tag]

    @property
    def spots(self) -> list[tuple[float, float]]:
        return [(x, y) for x, y, _ in self._seen.values()]


class Lookout:
    """Remembers when each place an enemy base could stand was last in sight.

    The army and the units sweeping the map share one, so that nobody walks
    back to a place that has just been looked at -- the razed enemy main above
    all, where every search used to start over.
    """

    def __init__(self, recent: float = 150.0):
        self.recent = recent
        self._seen: dict[tuple[float, float], float] = {}

    def update(self, spots: Sequence[tuple[float, float]], visible, now: float) -> None:
        """``visible(x, y)``: is that point in sight?"""
        for spot in spots:
            if visible(*spot):
                self._seen[spot] = now

    def mark(self, spot: tuple[float, float], now: float) -> None:
        self._seen[spot] = now

    def seen(self, spot: tuple[float, float]) -> float:
        return self._seen.get(spot, -math.inf)

    def pick(
        self,
        here: tuple[float, float],
        spots: Sequence[tuple[float, float]],
        now: float,
        taken: Iterable[tuple[float, float]] = (),
    ) -> tuple[float, float]:
        """The nearest place not looked at recently, or else the one looked at
        longest ago. Those in ``taken`` are left to whoever is going there."""
        taken = set(taken)
        free = [p for p in spots if p not in taken] or list(spots)
        stale = [p for p in free if now - self.seen(p) > self.recent]
        if stale:
            return min(stale, key=lambda p: (_dist(p, here), p))
        return min(free, key=self.seen)


class Hunt:
    """Where to attack.

    The nearest known enemy building while any is known, one behind dug-in
    Siege Tanks (``guns``) counting as further away. Once none is -- the
    main is razed but the game has not ended -- look at the enemy start if
    nobody has yet, then wherever ``lookout`` has not looked lately, nearest
    first, until something turns up.

    A stop also counts as visited after ``patience`` seconds without getting
    nearer: the middle of an army of forty never comes within ``arrive_radius``
    of a point it does not fit around, and it used to stand there until the
    game was called a draw.
    """

    def __init__(
        self,
        arrive_radius: float = 7.0,
        patience: float = 10.0,
        lookout: Optional[Lookout] = None,
    ):
        self.arrive_radius = arrive_radius
        self.patience = patience
        self.lookout = lookout or Lookout()
        self.goal: Optional[tuple[float, float]] = None
        self._since = 0.0
        self._nearest = math.inf
        self._nearer_at = 0.0
        self._asked_at = 0.0

    def target(
        self,
        army: tuple[float, float],
        structures: Sequence[tuple[float, float]],
        enemy_start: tuple[float, float],
        expansions: Sequence[tuple[float, float]],
        now: float = 0.0,
        guns: Sequence[tuple[float, float]] = (),
        taken: Iterable[tuple[float, float]] = (),
        priority_structures: Sequence[tuple[float, float]] = (),
    ) -> tuple[float, float]:
        if structures:
            self.goal = None
            prio = set(priority_structures)

            def cost(p: tuple[float, float]) -> float:
                bonus = 16.0 if p in prio else 0.0
                return _dist(p, army) + GUN_DETOUR * sum(_dist(p, g) < GUN_COVER for g in guns) - bonus

            return min(structures, key=lambda p: (cost(p), p))
        spots = search_spots(enemy_start, expansions)
        if self.goal is None:
            self._head_for(self._choose(army, spots, now, taken), now)
        distance = _dist(self.goal, army)
        if now - self._asked_at > 2.0:
            self._nearest = math.inf  # it was fighting, not walking there
        self._asked_at = now
        if distance < self._nearest - 1.0:
            self._nearest, self._nearer_at = distance, now
        if distance < self.arrive_radius or now - self._nearer_at > self.patience:
            self.lookout.mark(self.goal, now)
            self._head_for(self._choose(army, spots, now, taken), now)
        elif self.lookout.seen(self.goal) > self._since:
            self._head_for(self._choose(army, spots, now, taken), now)
        return self.goal

    def _choose(self, army, spots, now, taken) -> tuple[float, float]:
        start = spots[0]
        if self.lookout.seen(start) == -math.inf and start not in taken:
            return start
        return self.lookout.pick(army, spots, now, taken)

    def _head_for(self, goal: tuple[float, float], now: float) -> None:
        self.goal = goal
        self._since = self._nearer_at = now
        self._nearest = math.inf


class Sweep:
    """Sends a few units each to a different part of the map, to find the last
    enemy buildings while the army tours it at the pace of its slowest unit."""

    def __init__(self, size: int = 6, lookout: Optional[Lookout] = None):
        self.size = size
        self.lookout = lookout or Lookout()
        self._tours: dict[int, Hunt] = {}

    def __contains__(self, tag: int) -> bool:
        return tag in self._tours

    def reset(self) -> None:
        self._tours.clear()

    def targets(
        self,
        positions: Mapping[int, tuple[float, float]],
        spare: int,
        enemy_start: tuple[float, float],
        expansions: Sequence[tuple[float, float]],
        now: float,
        taken: Iterable[tuple[float, float]] = (),
        extra_targets: Sequence[tuple[float, float]] = (),
        max_size: Optional[int] = None,
    ) -> dict[int, tuple[float, float]]:
        """Where each sweeping unit goes. ``positions`` are the units that may
        be sent, by tag; at most ``spare`` of them are. ``taken`` is where the
        army itself is going. ``extra_targets`` lets multi-prong mop-up hit
        secondary known enemy bases simultaneously while also scanning fog."""
        self._tours = {t: v for t, v in self._tours.items() if t in positions}
        cap = self.size if max_size is None else max(self.size, max_size)
        size = max(0, min(cap, spare))
        if len(self._tours) > size:
            keep = list(self._tours.keys())[:size]
            self._tours = {t: self._tours[t] for t in keep}
        for tag in sorted(t for t in positions if t not in self._tours):
            if len(self._tours) >= size:
                break
            self._tours[tag] = Hunt(arrive_radius=5.0, lookout=self.lookout)
        taken = set(taken)
        out = {}
        # Reserve up to half of the sweepers for distant secondary enemy bases if any exist
        secondary = [
            p for p in extra_targets
            if all(_dist(p, t) > 12.0 for t in taken)
        ]
        sec_idx = 0
        for tag, tour in self._tours.items():
            others = {h.goal for t, h in self._tours.items() if t != tag and h.goal is not None}
            if sec_idx < len(secondary) and len(out) % 2 == 0:
                target = secondary[sec_idx]
                sec_idx += 1
                tour.goal = target
                out[tag] = target
                continue
            out[tag] = tour.target(
                positions[tag], (), enemy_start, expansions, now, taken=taken | others
            )
        return out


def search_spots(
    enemy_start: tuple[float, float], expansions: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Every place an enemy base could stand, the enemy start first."""
    return [enemy_start, *(p for p in expansions if _dist(p, enemy_start) > 3.0)]


GUARD_MARGIN = 1.5
"""How much stronger than a raid the units sent home against it are."""


def home_guard(
    tags: Sequence[int],
    xy: np.ndarray,
    supply: np.ndarray,
    free: np.ndarray,
    threat: tuple[float, float],
    threat_supply: float,
) -> set[int]:
    """The units that turn back against a raid while the rest attacks on: the
    ``free`` ones nearest to it, until they are clearly stronger than it."""
    away = np.hypot(xy[:, 0] - threat[0], xy[:, 1] - threat[1])
    guard: set[int] = set()
    sent = 0.0
    for i in np.argsort(away, kind="stable"):
        if sent >= GUARD_MARGIN * threat_supply:
            break
        if free[i]:
            guard.add(tags[i])
            sent += float(supply[i])
    return guard


def unopposed(own_supply: float, enemy_supply: float, broke_in: bool) -> bool:
    """Has a big army nothing left to fight but buildings? Sixty units are
    never tight, and stopping to gather every few seconds then only gives the
    enemy time to rebuild.

    ``broke_in``: has our army stood in the enemy main? Until it has, an enemy
    army we know nothing of is one we have not met, not one that is dead."""
    return (
        broke_in and own_supply >= MOP_UP_SUPPLY and enemy_supply <= MOP_UP_SHARE * own_supply
    )


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))
