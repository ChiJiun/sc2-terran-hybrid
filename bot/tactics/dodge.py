"""Getting out of the way of spells.

Pure logic, no sc2 import. The micro policy cannot do this: nothing in what it
sees tells it that a Psionic Storm is on the ground, so its units would stand in
one until it ended.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

MARGIN = 0.65
"""How far outside the edge counts as out: units are pushed about in a crowd."""

_DIRECTIONS = [(math.cos(a), math.sin(a)) for a in (2 * math.pi * k / 16 for k in range(16))]
_FURTHER = (0.0, 0.75, 1.5, 3.0)


def escape(
    at: tuple[float, float],
    body: float,
    dangers: Sequence[tuple[float, float, float]],
    walkable: Callable[[float, float], bool] | None = None,
) -> tuple[float, float] | None:
    """The nearest point clear of every danger, or None when already clear.

    ``dangers`` are ``(x, y, radius)`` circles and ``body`` the radius of the
    unit. Where no point tried is clear, the one furthest from the edges.
    When ``walkable`` is supplied, unwalkable/out-of-bounds candidates are
    skipped (falling back only if no walkable candidate exists at all).
    """

    def clearance(x: float, y: float) -> float:
        return min(math.hypot(x - dx, y - dy) - r for dx, dy, r in dangers) - body - MARGIN

    if not dangers:
        return None
    here = clearance(*at)
    if here >= 0.0:
        return None
    best, room = None, -math.inf
    fallback, fallback_room = None, -math.inf
    for further in _FURTHER:
        reach = -here + 0.05 + further
        for dx, dy in _DIRECTIONS:
            spot = (at[0] + reach * dx, at[1] + reach * dy)
            free = clearance(*spot)
            if walkable is None or walkable(*spot):
                if free > room:
                    best, room = spot, free
            elif free > fallback_room:
                fallback, fallback_room = spot, free
        if room >= 0.0:
            break
    return best if best is not None else fallback
