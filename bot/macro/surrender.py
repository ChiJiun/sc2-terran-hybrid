"""When a game is lost beyond doubt, and the bot may say so and leave.

Pure logic, no ``sc2``. Only for games against people and against itself: on a
ladder a game given up is a game lost, and a measurement must be played out.
"""

from __future__ import annotations

FROM_SECONDS = 360.0
"""An army lost before this can still be made up for."""
HOPELESS_SUPPLY = 35.0
OVERRUN_SUPPLY = 80.0
OVERRUN_RATIO = 4.0
OVERRUN_ENEMY = 25.0
LASTING_SECONDS = 45.0
"""Tried on 270 recorded games: held for 30 s these would have ended 95 of the
98 lost ones, two minutes early at the median, and none of the 148 won ones."""
GG_SECONDS = 3.0


def hopeless(seconds: float, supply_used: float, army: float, enemy_army: float) -> bool:
    """Almost nothing left, or an army a fraction of the one we know of."""
    if seconds < FROM_SECONDS:
        return False
    overrun = enemy_army >= OVERRUN_ENEMY and army * OVERRUN_RATIO < enemy_army
    return supply_used < HOPELESS_SUPPLY or (overrun and supply_used < OVERRUN_SUPPLY)


class Surrender:
    """Says ``"gg"`` once the game has been hopeless for a while, and
    ``"leave"`` a moment later."""

    def __init__(self) -> None:
        self._since: float | None = None
        self._said: float | None = None

    def update(self, seconds: float, supply_used: float, army: float, enemy_army: float) -> str | None:
        if self._said is not None:
            return "leave" if seconds >= self._said + GG_SECONDS else None
        if not hopeless(seconds, supply_used, army, enemy_army):
            self._since = None
            return None
        if self._since is None:
            self._since = seconds
        if seconds - self._since < LASTING_SECONDS:
            return None
        self._said = seconds
        return "gg"
