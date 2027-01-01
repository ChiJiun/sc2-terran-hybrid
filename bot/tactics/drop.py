"""Medivac drops: a few Marines flown round the edge of the map into the enemy's
mineral line while the army keeps him busy at the front.

Pure logic, no ``sc2`` import; ``bot/raider.py`` carries it out. What makes a
drop pay is knowing when to go: it lives off the seconds before the enemy army
is back, so it leaves on the first sight of a force it cannot beat, and does not
wait to see how the fight turns out.
"""

from __future__ import annotations

import math
from enum import Enum, auto

Point = tuple[float, float]

EDGE_INSET = 3.0
"""How far inside the playable area the ships fly."""

LOAD_SECONDS = 25.0
FLY_SECONDS = 110.0
RAID_SECONDS = 60.0
PICKUP_SECONDS = 9.0
"""How long each part may take at most. Who has not boarded by then stays."""

MIN_ABOARD = 0.6
"""Share of the team that must be aboard for the drop to set off."""

STRONGER = 1.1
"""Leave when the defenders in sight are worth this much more than the team."""

QUIET_SECONDS = 6.0
"""Leave when nothing has been in reach for this long."""

SHIP_RETREAT_HEALTH = 0.45

GUN_DETOUR = 25.0
"""A base may be this much nearer to our army for each gun less it has."""


class Phase(Enum):
    LOAD = auto()
    FLY = auto()
    RAID = auto()
    PICKUP = auto()
    HOME = auto()
    DONE = auto()


def edge_route(start: Point, goal: Point, area: tuple[float, float, float, float]) -> list[Point]:
    """Way points from ``start`` to ``goal`` along the edge of the map.

    ``area`` is ``(left, bottom, right, top)``. The straight line would lead over
    the middle, where the armies are. Goes round the shorter way.
    """
    left, bottom, right, top = (
        area[0] + EDGE_INSET, area[1] + EDGE_INSET, area[2] - EDGE_INSET, area[3] - EDGE_INSET)
    width, height = right - left, top - bottom
    corners = [(0.0, (left, bottom)), (width, (right, bottom)),
               (width + height, (right, top)), (2 * width + height, (left, top))]
    total = 2 * (width + height)

    def to_edge(p: Point) -> tuple[float, Point]:
        """The nearest point of the edge, and how far round it lies."""
        x, y = min(max(p[0], left), right), min(max(p[1], bottom), top)
        return min(
            (y - bottom, (x - left, (x, bottom))),
            (right - x, (width + y - bottom, (right, y))),
            (top - y, (width + height + right - x, (x, top))),
            (x - left, ((2 * width + height + top - y) % total, (left, y))),
        )[1]

    (a, first), (b, last) = to_edge(start), to_edge(goal)
    ahead = (b - a) % total
    if ahead <= total - ahead:
        passed = sorted(((c - a) % total, p) for c, p in corners if (c - a) % total < ahead)
    else:
        passed = sorted(((a - c) % total, p) for c, p in corners if (a - c) % total < total - ahead)
    return [first, *(p for _, p in passed), last, goal]


def stealth_route(
    start: Point,
    goal: Point,
    area: tuple[float, float, float, float],
    hazards: list[Point] | tuple[Point, ...] = (),
) -> list[Point]:
    """Choose whichever perimeter flank (clockwise vs counter-clockwise) stays
    furthest from known enemy vision / army ``hazards``. Falls back to the
    shorter ``edge_route`` when ``hazards`` is empty or both sides tie."""
    if not hazards:
        return edge_route(start, goal, area)
    left, bottom, right, top = (
        area[0] + EDGE_INSET, area[1] + EDGE_INSET, area[2] - EDGE_INSET, area[3] - EDGE_INSET)
    width, height = right - left, top - bottom
    corners = [(0.0, (left, bottom)), (width, (right, bottom)),
               (width + height, (right, top)), (2 * width + height, (left, top))]
    total = 2 * (width + height)

    def to_edge(p: Point) -> tuple[float, Point]:
        x, y = min(max(p[0], left), right), min(max(p[1], bottom), top)
        return min(
            (y - bottom, (x - left, (x, bottom))),
            (right - x, (width + y - bottom, (right, y))),
            (top - y, (width + height + right - x, (x, top))),
            (x - left, ((2 * width + height + top - y) % total, (left, y))),
        )[1]

    (a, first), (b, last) = to_edge(start), to_edge(goal)
    ahead = (b - a) % total
    cw = [first, *(p for _, p in sorted(((c - a) % total, p) for c, p in corners if (c - a) % total < ahead)), last, goal]
    ccw = [first, *(p for _, p in sorted(((a - c) % total, p) for c, p in corners if (a - c) % total < total - ahead)), last, goal]

    def clearance(route: list[Point]) -> tuple[float, float]:
        # Sample midpoints along each segment so an enemy sitting between two
        # corners is properly penalized.
        pts: list[Point] = []
        prev = start
        for p in route[:-1]:  # exclude goal itself (we want to reach goal)
            pts.append(p)
            pts.append(((prev[0] + p[0]) * 0.5, (prev[1] + p[1]) * 0.5))
            prev = p
        if not pts:
            return (1e9, 0.0)
        min_d = min(math.hypot(px - hx, py - hy) for px, py in pts for hx, hy in hazards)
        path_len = sum(math.hypot(a1[0] - b1[0], a1[1] - b1[1]) for a1, b1 in zip([start, *route[:-1]], route))
        return (min_d, -path_len)

    # Prefer the safer side if it yields >= 4 tiles better hazard clearance; otherwise shorter side.
    c_cw, l_cw = clearance(cw)
    c_ccw, l_ccw = clearance(ccw)
    if abs(c_cw - c_ccw) >= 4.0:
        return cw if c_cw > c_ccw else ccw
    return cw if l_cw >= l_ccw else ccw


def landing(hall: Point, minerals: list[Point]) -> Point:
    """Between the town hall and its minerals, where the workers are."""
    if not minerals:
        return hall
    mx = sum(p[0] for p in minerals) / len(minerals) - hall[0]
    my = sum(p[1] for p in minerals) / len(minerals) - hall[1]
    far = math.hypot(mx, my) or 1.0
    return hall[0] + mx / far * 4.5, hall[1] + my / far * 4.5


def pick_hall(halls: list[Point], guns: list[int], army: Point) -> Point:
    """The enemy base his army is least likely to be at, which is the one furthest
    from ours, unless ``guns`` that shoot flyers are known to stand there."""
    scored = zip(halls, guns)
    return max(scored, key=lambda h: math.hypot(h[0][0] - army[0], h[0][1] - army[1]) - GUN_DETOUR * h[1])[0]


class DropPlan:
    """Which part of the drop is on. The caller reports, this decides."""

    def __init__(self, team: int, now: float):
        self.team = team
        self.phase = Phase.LOAD
        self._since = now
        self._busy = now

    def _go(self, phase: Phase, now: float) -> None:
        self.phase = phase
        self._since = self._busy = now

    def update(
        self, now: float, *, ships: int, aboard: int, on_ground: int, ship_health: float,
        at_goal: bool, can_land: bool, at_home: bool, team_supply: float, defenders: float, prey: bool,
    ) -> Phase:
        """``defenders`` is the supply of the armed enemies near the team, ``prey``
        whether there is anything there to shoot at, and ``can_land`` whether the
        ships are over open ground in the enemy base."""
        spent = now - self._since
        if ships == 0 or aboard + on_ground == 0:
            # Nobody to fly, or nobody to fly for.
            self._go(Phase.DONE, now)
        elif self.phase is Phase.LOAD:
            if on_ground == 0 or spent > LOAD_SECONDS:
                enough = aboard >= MIN_ABOARD * self.team
                self._go(Phase.FLY if enough else Phase.HOME, now)
        elif self.phase is Phase.FLY:
            if at_goal:
                self._go(Phase.RAID, now)
            elif ship_health < SHIP_RETREAT_HEALTH and can_land:
                # Past the guns already: flying back means passing them again.
                self._go(Phase.RAID, now)
            elif ship_health < SHIP_RETREAT_HEALTH or spent > FLY_SECONDS:
                self._go(Phase.HOME, now)
        elif self.phase is Phase.RAID:
            if prey or aboard:
                self._busy = now
            if (
                defenders > STRONGER * team_supply
                or now - self._busy > QUIET_SECONDS
                or spent > RAID_SECONDS
            ):
                self._go(Phase.PICKUP, now)
        elif self.phase is Phase.PICKUP:
            if on_ground == 0 or spent > PICKUP_SECONDS:
                self._go(Phase.HOME if aboard else Phase.DONE, now)
        elif self.phase is Phase.HOME:
            if aboard == 0 or (not at_home and spent > FLY_SECONDS):
                self._go(Phase.DONE, now)
        return self.phase
