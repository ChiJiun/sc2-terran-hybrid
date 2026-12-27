"""What a Raven does with its energy. Pure logic, no ``sc2``.

Its worth is mostly that it sees what is cloaked or burrowed, which it does by
being there. On top of that it takes one big machine out of a fight, or weakens
a crowd before the army shoots at it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import AbstractSet, Optional, Sequence

SPELL_ENERGY = 75.0
SPELL_REACH = 12.0
"""How far off a target may be. The Raven has to fly the last bit itself."""

MISSILE_RADIUS = 2.9
MISSILE_MIN_SUPPLY = 8.0
"""Worth a missile: this much supply in one place."""
MISSILE_LASTS = 15.0
"""A second missile on the same crowd within this many seconds is wasted."""

MATRIX_WORTH = {
    "BATTLECRUISER": 10, "CARRIER": 9, "TEMPEST": 8, "COLOSSUS": 8, "THOR": 7, "THORAP": 7,
    "SIEGETANKSIEGED": 7, "DISRUPTOR": 6, "IMMORTAL": 6, "WARPPRISM": 3, "SIEGETANK": 3,
    "RAVEN": 3, "LIBERATORAG": 5, "VOIDRAY": 3,
}
"""Machines and what it is worth to switch one off for a few seconds."""


@dataclass(frozen=True)
class Foe:
    tag: int
    kind: str
    x: float
    y: float
    supply: float


@dataclass(frozen=True)
class Spell:
    name: str
    """``matrix`` or ``missile``."""
    target: int


def choose_spell(
    at: tuple[float, float],
    energy: float,
    foes: Sequence[Foe],
    taken: AbstractSet[int] = frozenset(),
    hit: Sequence[tuple[float, float]] = (),
) -> Optional[Spell]:
    """The spell to cast now, if any. ``taken`` are targets another Raven has,
    ``hit`` where missiles have gone in the last ``MISSILE_LASTS`` seconds."""
    if energy < SPELL_ENERGY:
        return None
    near = [f for f in foes if math.dist(at, (f.x, f.y)) <= SPELL_REACH and f.tag not in taken]
    machines = [f for f in near if f.kind in MATRIX_WORTH]
    best = max(machines, key=lambda f: (MATRIX_WORTH[f.kind], -math.dist(at, (f.x, f.y)), f.tag), default=None)
    if best is not None and MATRIX_WORTH[best.kind] >= 5:
        return Spell("matrix", best.tag)

    def crowd(f: Foe) -> float:
        return sum(g.supply for g in near if math.dist((f.x, f.y), (g.x, g.y)) <= MISSILE_RADIUS)

    fresh = [f for f in near if all(math.dist(p, (f.x, f.y)) > 2 * MISSILE_RADIUS for p in hit)]
    middle = max(fresh, key=lambda f: (crowd(f), f.tag), default=None)
    if middle is not None and crowd(middle) >= MISSILE_MIN_SUPPLY:
        return Spell("missile", middle.tag)
    return Spell("matrix", best.tag) if best is not None else None
