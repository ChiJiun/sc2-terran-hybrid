"""Building placement geometry: candidate sites, in preference order.

Pure, like ``build_order.py``: it proposes coordinates and the executor asks
the game which of them are actually free. Keeping the geometry here means the
rules that matter can be unit-tested without a map:

* production buildings keep a free lane and room for their add-on, so a
  Barracks never blocks its neighbour's Reactor or walls units in;
* a building never closes off a corner of the terrain: the units it makes come
  out there and could never leave;
* nothing is placed in the mineral line, where it would lengthen every
  worker's trip for the rest of the game.

Coordinates are plain ``(x, y)`` tuples in game units.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

Point = tuple[float, float]

# A 3x3 production building plus its 2x2 add-on to the right is 5 wide; the
# seventh column is the lane units walk out through.
PRODUCTION_COL_GAP = 7.0
PRODUCTION_ROW_GAP = 5.0
ADDON_OFFSET: Point = (2.5, -0.5)

POCKET_REACH = 12
"""How far around a building to look for a way out. Ground that gets this far
is taken to be open."""
MIN_POCKET = 3
"""Closed-off cells that are too few for a unit to stand in do no harm."""
WORKER_ROOM = 0.4
"""Half an SCV, which walks beside whatever it passes."""
TURRET_COVER = 9.0
"""A Turret reaches 7. On some maps there is a cliff right behind the minerals,
and the end of the line is the nearest place that is free."""
TANK_BODY = 2
"""Cells a Siege Tank or Thor is wide."""


def snap_3x3(p: Point) -> Point:
    """Centre of the 3x3 footprint containing ``p`` (odd sizes sit on .5)."""
    return (math.floor(p[0]) + 0.5, math.floor(p[1]) + 0.5)


def snap_2x2(p: Point) -> Point:
    """Centre of the nearest 2x2 footprint (even sizes sit on integers)."""
    return (float(round(p[0])), float(round(p[1])))


def addon_site(p: Point) -> Point:
    return (p[0] + ADDON_OFFSET[0], p[1] + ADDON_OFFSET[1])


def in_mineral_line(p: Point, townhall: Point, resources: Point, *, half_width: float = 9.0) -> bool:
    """True if ``p`` lies in the strip between a townhall and its resources.

    ``resources`` is the centroid of the base's mineral fields and geysers.
    """
    dx, dy = resources[0] - townhall[0], resources[1] - townhall[1]
    length = math.hypot(dx, dy)
    if length == 0.0:
        return False
    ux, uy = dx / length, dy / length
    px, py = p[0] - townhall[0], p[1] - townhall[1]
    along = px * ux + py * uy
    across = abs(px * -uy + py * ux)
    # Anything on the resource side of the townhall, out to just past the
    # minerals themselves, is traffic.
    return 1.0 < along < length + 3.0 and across < half_width


def blocks_mining(p: Point, half: float, paths: Sequence[tuple[Point, Point]]) -> bool:
    """Would a building ``2 * half`` wide at ``p`` stand in the way of SCVs?
    ``paths`` are (townhall, resource) pairs, for every base: the strip of
    ``in_mineral_line`` is only drawn for one."""
    for (ax, ay), (bx, by) in paths:
        dx, dy = bx - ax, by - ay
        length = dx * dx + dy * dy
        if not length:
            continue
        f = min(1.0, max(0.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / length))
        off = max(abs(p[0] - ax - f * dx), abs(p[1] - ay - f * dy))
        if off < half + WORKER_ROOM:
            return True
    return False


def turret_sites(near: Point, townhall: Point, paths: Sequence[tuple[Point, Point]]) -> list[Point]:
    """Places for a Missile Turret that cover the mineral line at ``near``
    without standing in it, closest first."""
    base = snap_2x2(near)
    sites = [(base[0] + i, base[1] + j) for i in range(-9, 10) for j in range(-9, 10)]
    return sorted(
        (
            s for s in sites
            if math.dist(s, near) <= TURRET_COVER and math.dist(s, townhall) <= 11.0
            and not blocks_mining(s, 1.0, paths)
        ),
        key=lambda s: (math.dist(s, near), s),
    )


def production_sites(origin: Point, *, cols: int = 5, rows: int = 5) -> list[Point]:
    """A lattice of production-building sites around ``origin``, nearest first.

    Sites in one row are ``PRODUCTION_COL_GAP`` apart and rows are
    ``PRODUCTION_ROW_GAP`` apart, so any two sites leave room for both add-ons
    and a lane between them.
    """
    base = snap_3x3(origin)
    sites: list[Point] = []
    for i in range(-(cols // 2), cols // 2 + 1):
        for j in range(-(rows // 2), rows // 2 + 1):
            sites.append((base[0] + i * PRODUCTION_COL_GAP, base[1] + j * PRODUCTION_ROW_GAP))
    sites.sort(key=lambda s: (math.hypot(s[0] - base[0], s[1] - base[1]), s))
    return sites


def footprints_clash(a: Point, b: Point) -> bool:
    """Would production buildings at ``a`` and ``b`` (each with an add-on, plus
    a one-cell lane) overlap? Used to keep a new site clear of existing
    buildings that were not placed on the lattice."""
    # Footprint incl. add-on spans x in [-1.5, 4.5], y in [-1.5, 1.5].
    return abs(a[0] - b[0]) < 7.0 and abs(a[1] - b[1]) < 4.0


def makes_pocket(
    site: Point, pathable: Callable[[int, int], bool], body: int = 1, *, addon: bool = True
) -> bool:
    """Would a 3x3 building at ``site``, with its ``addon``, leave ground next
    to it that nobody can walk out of?

    Its units come out on that ground. On one ladder map a Barracks closed the
    mouth of a corner between cliffs, and 27 Marines stood in there all game
    while the rest of the army kept turning back to wait for them.
    ``pathable(x, y)`` says whether a map cell can be walked on now. ``body`` is
    the width in cells of what has to get out: a lane one cell wide lets
    Marines through and shuts in every Siege Tank (``TANK_BODY``). For those a
    building that cuts the ground beside it in two is as bad, however large the
    halves: a Bunker in the last gap leaves a whole main without a way out.
    """
    x0, y0 = math.floor(site[0]) - 1, math.floor(site[1]) - 1
    built = {(x0 + i, y0 + j) for i in range(3) for j in range(3)}
    if addon:
        built |= {(x0 + 3 + i, y0 + j) for i in range(2) for j in range(2)}

    def fits(x: int, y: int) -> bool:
        """Can the body stand with its lowest corner on this cell?"""
        return all(
            (x + i, y + j) not in built and pathable(x + i, y + j)
            for i in range(body) for j in range(body)
        )

    beside = {
        (x + i, y + j) for x, y in built for i in range(-body, 2) for j in range(-body, 2)
    }
    seen: set[tuple[int, int]] = set()
    ways_out = 0
    for start in sorted(beside):
        if start in seen or not fits(*start):
            continue
        seen.add(start)
        todo, size, is_open = [start], 0, False
        while todo:
            x, y = todo.pop()
            size += 1
            if max(abs(x - x0), abs(y - y0)) >= POCKET_REACH:
                is_open = True
                continue
            # Straight steps only: units do not fit through a diagonal gap.
            for cell in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if cell not in seen and fits(*cell):
                    seen.add(cell)
                    todo.append(cell)
        if not is_open and size >= (MIN_POCKET if body == 1 else 1):
            return True
        ways_out += is_open
    return body > 1 and ways_out > 1


def nearby_sites(origin: Point, *, radius: int = 24, step: int = 2) -> list[Point]:
    """Every ``step``-th 3x3 site within ``radius`` of ``origin``, nearest
    first: for when the lattice is full."""
    base = snap_3x3(origin)
    sites = [
        (base[0] + i, base[1] + j)
        for i in range(-radius, radius + 1, step) for j in range(-radius, radius + 1, step)
        if math.hypot(i, j) <= radius
    ]
    return sorted(sites, key=lambda s: (math.hypot(s[0] - base[0], s[1] - base[1]), s))


def depot_sites(
    townhall: Point,
    resources: Point,
    production: Point,
    *,
    radii: tuple[float, ...] = (9.0, 11.0, 13.0, 15.0),
    step_degrees: int = 30,
) -> list[Point]:
    """Supply Depot sites on rings around the townhall.

    Skips the mineral line and the side production buildings go on, and
    prefers the directions furthest from production -- Depots are the
    buildings we can best afford to tuck out of the way.
    """
    pdx, pdy = production[0] - townhall[0], production[1] - townhall[1]
    plen = math.hypot(pdx, pdy) or 1.0
    scored: list[tuple[float, float, Point]] = []
    for radius in radii:
        for deg in range(0, 360, step_degrees):
            rad = math.radians(deg)
            ux, uy = math.cos(rad), math.sin(rad)
            p = snap_2x2((townhall[0] + radius * ux, townhall[1] + radius * uy))
            if in_mineral_line(p, townhall, resources):
                continue
            towards_production = (ux * pdx + uy * pdy) / plen
            if towards_production > 0.5:  # within 60 degrees of the production side
                continue
            scored.append((radius, towards_production, p))
    scored.sort()
    seen: set[Point] = set()
    out: list[Point] = []
    for _, _, p in scored:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out
