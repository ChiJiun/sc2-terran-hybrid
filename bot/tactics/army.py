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

from enum import IntEnum
from typing import Optional, Sequence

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

    def reset(self) -> None:
        self.main.clear()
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
        waiting = int(outside.sum())
        if waiting == 0:
            self.convoy_moving = False
        elif waiting >= self.batch:
            self.convoy_moving = True
        other = Role.CONVOY if self.convoy_moving else Role.HOLD
        return [Role.MAIN if m else other for m in in_main], centre


class Hunt:
    """Where to attack.

    The nearest known enemy building while any is known. Once none is -- the
    main is razed but the game has not ended -- tour the enemy start and then
    every expansion, nearest to the enemy first, until something turns up.
    """

    def __init__(self, arrive_radius: float = 7.0):
        self.arrive_radius = arrive_radius
        self._order: list[tuple[float, float]] = []
        self._index = 0

    def reset(self) -> None:
        self._index = 0

    def target(
        self,
        army: tuple[float, float],
        structures: Sequence[tuple[float, float]],
        enemy_start: tuple[float, float],
        expansions: Sequence[tuple[float, float]],
    ) -> tuple[float, float]:
        if structures:
            self._index = 0
            return min(structures, key=lambda p: (_dist(p, army), p))
        if not self._order:
            rest = sorted(
                (p for p in expansions if _dist(p, enemy_start) > 3.0),
                key=lambda p: (_dist(p, enemy_start), p),
            )
            self._order = [enemy_start, *rest]
        current = self._order[self._index % len(self._order)]
        if _dist(current, army) < self.arrive_radius:
            self._index += 1
            current = self._order[self._index % len(self._order)]
        return current


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))
