"""When a Siege Tank should be dug in.

Pure logic over positions, like ``bot/tactics/army.py``: no ``sc2`` import. A
sieged Tank does three times the damage at nearly twice the range but cannot
move, so the whole skill is deciding early enough and packing up late enough.
"""

from __future__ import annotations

from enum import Enum, auto

import numpy as np

SIEGE_RANGE = 13.0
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
            shootable = bool(((d > TOO_CLOSE) & (d <= STAY_RANGE)).any())
            if holding[i] or shootable:
                self._needed[tag] = now
            waited = now - self._needed.setdefault(tag, now)
            out.append(Dig.OUT if waited > self.linger else Dig.KEEP)
        return out
