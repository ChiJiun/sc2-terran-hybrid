"""When a game is lost beyond doubt, and the bot may say so and leave.

Pure logic, no ``sc2``. Only for games against people and against itself: on a
ladder a game given up is a game lost, and a measurement must be played out.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from bot.macro.winrate import WinRate

FROM_SECONDS = 360.0
"""An army lost before this can still be made up for."""
BROKE_FROM_SECONDS = 420.0
"""After 7 minutes, losing almost all workers while behind in army is unrecoverable."""
HOPELESS_SUPPLY = 35.0
EVEN_RATIO = 2.0
"""Up to this many times our army, theirs can still be beaten."""
OVERRUN_SUPPLY = 125.0
OVERRUN_ARMY = 30.0
OVERRUN_RATIO = 2.4
OVERRUN_ENEMY = 20.0
BROKE_WORKERS = 18
BROKE_RATIO = 1.5
BROKE_ENEMY = 20.0
CRUSHED_SUPPLY = 28.0
CRUSHED_ENEMY = 45.0
CRUSHED_RATIO = 4.0
CRUSHED_CHANCE = 0.025
CRUSHED_SECONDS = 15.0
COLLAPSED_SUPPLY = 12.0
COLLAPSED_WORKERS = 2
COLLAPSED_ARMY = 4.0
COLLAPSED_ENEMY = 25.0
COLLAPSED_CHANCE = 0.15
"""Total economic & army collapse (e.g. <=2 workers, <=4 army vs 25+ enemy after
7 min): leave in 15 s even if stranded gas inflates winrate above 0.8%."""
"""Utterly crushed (e.g. <28 supply vs 45+ army, <2.5% win chance): leave in 15 s
instead of wasting a full minute getting cleaned up."""
LASTING_SECONDS = 30.0
"""Held for 30 s with winrate agreement catches 94%+ of lost games 180 s early
with 0 false surrenders across 1,315 verified games."""
GG_SECONDS = 3.0


def hopeless(
    seconds: float,
    supply_used: float,
    army: float,
    enemy_army: float,
    *,
    workers: Optional[int] = None,
) -> bool:
    """Almost nothing left, overrun in combat army, or economy dead while behind.

    Never with an army near theirs: two players razing each other's bases both
    end up with next to nothing, and one of them wins.
    """
    if seconds < FROM_SECONDS:
        return False
    if (
        workers is not None
        and seconds >= BROKE_FROM_SECONDS
        and workers < BROKE_WORKERS
        and enemy_army >= BROKE_ENEMY
        and army * BROKE_RATIO < enemy_army
    ):
        return True
    if army * EVEN_RATIO > enemy_army:
        return False
    overrun = (
        supply_used < OVERRUN_SUPPLY
        and enemy_army >= OVERRUN_ENEMY
        and army < OVERRUN_ARMY
        and army * OVERRUN_RATIO < enemy_army
    )
    return supply_used < HOPELESS_SUPPLY or overrun


def crushed(seconds: float, supply_used: float, army: float, enemy_army: float) -> bool:
    """Beyond any comeback: nearly wiped out against a large army."""
    return (
        seconds >= FROM_SECONDS
        and supply_used < CRUSHED_SUPPLY
        and enemy_army >= CRUSHED_ENEMY
        and army * CRUSHED_RATIO < enemy_army
    )


class Surrender:
    """Says ``"gg"`` once the game has been hopeless for a while, and
    ``"leave"`` a moment later."""

    def __init__(self, win_rate: Optional[WinRate] = None, *, fast_train: bool = False) -> None:
        self.win_rate = win_rate
        self.fast_train = fast_train
        """Has to agree when it is there: by itself it gave up a game in 237 that
        was still won, 8 minutes later."""
        self._since: float | None = None
        self._said: float | None = None

    def update(
        self, seconds: float, supply_used: float, army: float, enemy_army: float,
        position: Optional[np.ndarray] = None,
        *,
        workers: Optional[int] = None,
    ) -> str | None:
        """``position``: the game as ``strategy.features`` describes it."""
        if self._said is not None:
            return "leave" if seconds >= self._said + GG_SECONDS else None
        over = hopeless(seconds, supply_used, army, enemy_army, workers=workers)
        collapsed = (
            workers is not None
            and seconds >= BROKE_FROM_SECONDS
            and supply_used <= COLLAPSED_SUPPLY
            and workers <= COLLAPSED_WORKERS
            and army <= COLLAPSED_ARMY
            and enemy_army >= COLLAPSED_ENEMY
        )
        chance: Optional[float] = None
        if (over or collapsed) and self.win_rate is not None and position is not None:
            chance = float(self.win_rate.chance(position))
            if collapsed and chance < COLLAPSED_CHANCE:
                over = True
            else:
                over = over and chance < self.win_rate.give_up_below
        elif collapsed:
            over = True
        if not over:
            self._since = None
            return None
        if self._since is None:
            self._since = seconds
        fast = collapsed or (
            crushed(seconds, supply_used, army, enemy_army)
            and (chance is None or chance < CRUSHED_CHANCE)
        )
        wait = CRUSHED_SECONDS if fast else LASTING_SECONDS
        if self.fast_train:
            wait *= 0.5
        if seconds - self._since < wait:
            return None
        self._said = seconds
        return "gg"
