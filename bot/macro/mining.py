"""Shorter mining trips. Pure geometry, no ``sc2``.

Left alone, an SCV brakes before it touches a mineral field or the townhall.
Told to move to the edge and only then to mine or deliver, it arrives at full
speed.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

Point = tuple[float, float]

NEAR, FAR = 0.75, 2.0
"""How far from the edge the order is worth giving: closer, the SCV has begun to
brake; further away, the walk is better left to the game's own path."""
FIELD_REACH = 1.325
"""From the centre of a mineral field to an SCV that mines it."""


def _towards(a: Point, b: Point, length: float) -> Point:
    d = math.dist(a, b)
    if d < 1e-6:
        return a
    return a[0] + (b[0] - a[0]) * length / d, a[1] + (b[1] - a[1]) * length / d


def field_edge(field: Point, hall: Point, others: Sequence[Point] = ()) -> Point:
    """Where to stand to mine ``field``, on the side of the townhall and not
    inside one of the ``others`` next to it."""
    edge = _towards(field, hall, FIELD_REACH)
    for other in others:
        if other != field and math.dist(edge, other) < FIELD_REACH:
            # Slide away from the neighbour, still in reach of the field.
            away = _towards(other, edge, FIELD_REACH)
            edge = _towards(field, away, FIELD_REACH)
    return edge


def run_to(scv: Point, edge: Point) -> Optional[Point]:
    """``edge`` if this is the moment to run there, else None."""
    return edge if NEAR < math.dist(scv, edge) < FAR else None


def to_hall(scv: Point, hall: Point, hall_radius: float, scv_radius: float) -> Optional[Point]:
    """Where to run to deliver; None when it is not the moment."""
    return run_to(scv, _towards(hall, scv, hall_radius + scv_radius))


def assign_patches(
    workers: Sequence[tuple[int, Point]],
    patches: Sequence[tuple[int, Point, float]],
    cap: int = 2,
) -> dict[int, int]:
    """Assign each worker tag to a mineral patch tag, filling near patches first.

    ``patches`` holds ``(patch_tag, patch_xy, dist_to_hall)``. Pass 1 gives every
    patch up to 1 worker (closest patches first); pass 2 tops near patches up to
    ``cap`` (2) workers so opening splits and steady mining maximise income.
    """
    if not workers or not patches:
        return {}
    ordered_patches = sorted(patches, key=lambda p: (p[2], p[0]))
    remaining = list(workers)
    assigned: dict[int, int] = {}
    for _round in range(cap):
        for ptag, pxy, _ in ordered_patches:
            if not remaining:
                return assigned
            best_i = min(range(len(remaining)), key=lambda i: math.dist(remaining[i][1], pxy))
            wtag, _ = remaining.pop(best_i)
            assigned[wtag] = ptag
    # Any surplus workers above cap * patches go to their nearest patch.
    for wtag, wxy in remaining:
        ptag = min(ordered_patches, key=lambda p: math.dist(wxy, p[1]))[0]
        assigned[wtag] = ptag
    return assigned
