"""Which base to take next, and where SCVs go when there is nothing left at home.

python-sc2 picks the nearest free spot. That is right for the first bases and
wrong later on: it goes back to a spot that is already mined out, and it sends
one SCV after another to a spot the enemy is standing on.

Pure logic; it does not import sc2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

Point = tuple[float, float]

MIN_PATCHES = 4
"""Fewer mineral patches than this do not pay for a Command Center."""
ENEMY_NEAR = 15.0
TRY_WINDOW = 120.0
"""Seconds for which an attempt that came to nothing counts against a spot."""
MAX_TRIES = 2
SAFETY_WEIGHT = 0.12
"""How much walking distance we trade for a base further from the enemy start."""
RICH_BONUS = 8.0
"""Effective walking-distance bonus for a safe Gold / Rich Mineral base."""


@dataclass(frozen=True)
class Site:
    x: float
    y: float
    path: float
    """Walking distance from our main."""
    patches: int
    enemy_dist: float = 0.0
    """Distance from the enemy start location (larger = safer side of map)."""
    rich: bool = False
    """Whether this expansion holds Gold / Rich Mineral fields."""


def near_any(p: Point, others: Sequence[Point], radius: float) -> bool:
    return any(math.hypot(p[0] - o[0], p[1] - o[1]) < radius for o in others)


def rank_sites(
    sites: Sequence[Site],
    enemies: Sequence[Point],
    tries: Mapping[Point, Sequence[float]],
    now: float,
) -> list[Site]:
    """Spots worth a base, best first: nearest & safest (favoring Gold/Rich
    expansions when safe), except that the ones we keep failing to take come
    last. Those next to the enemy are left out."""

    def failing(s: Site) -> bool:
        return sum(now - t < TRY_WINDOW for t in tries.get((s.x, s.y), ())) >= MAX_TRIES

    def score(s: Site) -> float:
        return s.path - SAFETY_WEIGHT * s.enemy_dist - (RICH_BONUS if s.rich else 0.0)

    good = [
        s for s in sites
        if s.patches >= MIN_PATCHES and not near_any((s.x, s.y), enemies, ENEMY_NEAR)
    ]
    return sorted(good, key=lambda s: (failing(s), score(s)))
