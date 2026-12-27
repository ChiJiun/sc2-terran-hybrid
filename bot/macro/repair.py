"""Which SCV repairs what. Pure logic, no ``sc2``."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

HANDS = {
    "BUNKER": 4, "PLANETARYFORTRESS": 6, "MISSILETURRET": 2,
    "THOR": 4, "THORAP": 4, "BATTLECRUISER": 4,
    "SIEGETANK": 3, "SIEGETANKSIEGED": 3, "CYCLONE": 2, "HELLION": 1, "HELLIONTANK": 1,
    "MEDIVAC": 2, "VIKINGFIGHTER": 2, "VIKINGASSAULT": 2, "RAVEN": 2, "BANSHEE": 2,
    "LIBERATOR": 2, "LIBERATORAG": 2,
}
"""SCVs worth putting on one of these at a time."""
BUILDING_HANDS = 2

UNDER_ATTACK = frozenset({"BUNKER", "PLANETARYFORTRESS", "MISSILETURRET"})
"""Repaired while the enemy is next to them; that is when it counts."""

WORTH_IT = 0.05
"""Share of the health missing below which nobody is sent."""


@dataclass(frozen=True)
class Damaged:
    tag: int
    kind: str
    x: float
    y: float
    missing: float
    """Share of its health that is gone, 0 to 1."""
    building: bool = False
    enemies_near: bool = False


def hands(d: Damaged) -> int:
    return HANDS.get(d.kind, BUILDING_HANDS)


def urgency(d: Damaged) -> tuple:
    """Highest first: a Bunker being shot at, then vehicles, then the rest."""
    return (d.kind in UNDER_ATTACK and d.enemies_near, not d.building, d.missing)


def assign(
    damaged: Sequence[Damaged],
    workers: Mapping[int, tuple[float, float]],
    current: Mapping[int, int],
    *,
    limit: int,
    reach: float,
) -> dict[int, int]:
    """Who repairs what from now on: worker tag to target tag.

    Workers stay with what they are repairing until it is whole. ``limit`` is
    how many may repair at once, ``reach`` how far one is sent.
    """
    jobs = sorted(
        (
            d for d in damaged
            if d.missing >= WORTH_IT and (not d.enemies_near or d.kind in UNDER_ATTACK)
        ),
        key=urgency, reverse=True,
    )
    wanted = {d.tag: hands(d) for d in jobs}
    out: dict[int, int] = {}
    for w, target in current.items():
        if w in workers and wanted.get(target, 0) > 0 and len(out) < limit:
            out[w] = target
            wanted[target] -= 1
    for d in jobs:
        free = sorted(
            (math.dist(p, (d.x, d.y)), w) for w, p in workers.items() if w not in out)
        for distance, w in free[:wanted[d.tag]]:
            if len(out) >= limit or distance > reach:
                break
            out[w] = d.tag
    return out
