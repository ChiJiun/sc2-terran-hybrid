"""Building placement geometry: candidate sites, in preference order.

Pure, like ``build_order.py``: it proposes coordinates and the executor asks
the game which of them are actually free. Keeping the geometry here means the
two rules that matter can be unit-tested without a map:

* production buildings keep a free lane and room for their add-on, so a
  Barracks never blocks its neighbour's Reactor or walls units in;
* nothing is placed in the mineral line, where it would lengthen every
  worker's trip for the rest of the game.

Coordinates are plain ``(x, y)`` tuples in game units.
"""

from __future__ import annotations

import math

Point = tuple[float, float]

# A 3x3 production building plus its 2x2 add-on to the right is 5 wide; the
# seventh column is the lane units walk out through.
PRODUCTION_COL_GAP = 7.0
PRODUCTION_ROW_GAP = 5.0
ADDON_OFFSET: Point = (2.5, -0.5)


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
