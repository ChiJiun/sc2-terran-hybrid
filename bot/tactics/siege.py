"""When a Siege Tank should be dug in.

Pure logic over positions, like ``bot/tactics/army.py``: no ``sc2`` import. A
sieged Tank does three times the damage at nearly twice the range but cannot
move, so the whole skill is deciding early enough and packing up late enough.
"""

from __future__ import annotations

from enum import Enum, auto

import numpy as np

SIEGE_RANGE = 14.0
TOO_CLOSE = 3.5
"""A sieged Tank cannot shoot what stands this near to it (range 2 plus the
radii), so it does not dig in on top of an enemy."""

STAY_RANGE = 15.5
"""Wider than the range that starts a siege, so a Tank does not pack up over an
enemy that stepped back for a moment."""

MIN_TARGET_SUPPLY = 3.0
"""Less than this in range is shot unsieged: digging in and out takes five
seconds, and a lone scout must not stop the army."""


class Dig(Enum):
    KEEP = auto()
    IN = auto()
    OUT = auto()


GUN_REACH = 14.5
"""What a dug-in Tank hits, with the size of its target and a step to spare."""
ASSAULT_PATIENCE = 20.0
"""Tanks that are not in place by now are not coming."""
ASSAULT_LASTS = 15.0
"""Once begun it is seen through: turning back under fire costs the most."""


class Assault:
    """Whether to run at dug-in enemy Tanks now or let our own dig in first."""

    def __init__(self, enough: int = 3):
        self.enough = enough
        self._since: float | None = None
        self._seen = 0.0
        self._until = -np.inf

    def go(self, guns: np.ndarray, tanks: np.ndarray, sieged: np.ndarray, now: float) -> bool:
        """``tanks`` are all of ours with the army; fewer than ``enough`` are
        not worth waiting for."""
        if self._since is None or now - self._seen > 5.0:
            self._since = now
        self._seen = now
        if now < self._until or len(tanks) < self.enough:
            return True
        reach = np.hypot(*(tanks[:, None, :] - guns[None, :, :]).transpose(2, 0, 1)).min(axis=1)
        ready = int((sieged & (reach <= GUN_REACH)).sum())
        if 2 * ready >= len(tanks) or now - self._since > ASSAULT_PATIENCE:
            self._until = now + ASSAULT_LASTS
            return True
        return False


class SiegeControl:
    """Siege decisions for all our Tanks, with memory of when each was needed."""

    def __init__(self, linger: float = 3.0):
        self.linger = linger
        self._needed: dict[int, float] = {}

    def reset(self) -> None:
        self._needed.clear()

    def forget(self, tag: int) -> None:
        self._needed.pop(tag, None)

    def update(
        self,
        tags: list[int],
        xy: np.ndarray,
        sieged: list[bool],
        enemy_xy: np.ndarray,
        enemy_supply: np.ndarray,
        holding: list[bool],
        now: float,
    ) -> list[Dig]:
        """One decision per Tank.

        ``enemy_*`` describe ground targets only. ``holding`` marks Tanks that
        stand where they are meant to defend: those dig in with no enemy near.
        """
        if len(enemy_xy) and len(xy):
            delta = xy[:, None, :] - enemy_xy[None, :, :]
            dist = np.hypot(delta[..., 0], delta[..., 1])
        else:
            dist = np.full((len(xy), 1), np.inf)
            enemy_supply = np.zeros(1)
        out = []
        want_out: list[tuple[int, float]] = []
        sieged_total = 0
        for i, tag in enumerate(tags):
            d = dist[i]
            if not sieged[i]:
                in_range = float(enemy_supply[d <= SIEGE_RANGE].sum())
                near = float(d.min())
                dig = near > TOO_CLOSE and (holding[i] or in_range >= MIN_TARGET_SUPPLY)
                if dig:
                    self._needed[tag] = now
                out.append(Dig.IN if dig else Dig.KEEP)
                continue
            sieged_total += 1
            shootable = bool(((d > TOO_CLOSE) & (d <= STAY_RANGE)).any())
            if holding[i] or shootable:
                self._needed[tag] = now
            waited = now - self._needed.setdefault(tag, now)
            if waited > self.linger:
                want_out.append((i, float(d.min())))
            out.append(Dig.KEEP)
        if want_out:
            # Leapfrog when enemies are nearby: unsiege at most half the sieged
            # tanks at once (furthest from the enemy first) so the rest cover them.
            enemy_near = any(d_min < STAY_RANGE + 10.0 for _, d_min in want_out)
            limit = max(1, sieged_total // 2) if (enemy_near and sieged_total >= 2) else len(want_out)
            want_out.sort(key=lambda item: -item[1])
            for idx, _ in want_out[:limit]:
                out[idx] = Dig.OUT
        return out
