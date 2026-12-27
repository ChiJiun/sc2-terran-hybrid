"""Which bases the SCVs should leave for a while.

Pure logic, no ``sc2``. A base that falls costs 400 minerals; the twenty SCVs
that went on mining under fire cost more, and take longer to replace.
"""

from __future__ import annotations

from typing import Mapping

DANGER_SUPPLY = 6.0
"""Less than this is a raid the units at home deal with."""
STAY_AWAY_SECONDS = 6.0


class Evacuation:
    def __init__(self) -> None:
        self._until: dict[int, float] = {}

    def update(self, bases: Mapping[int, tuple[float, float]], now: float) -> set[int]:
        """``bases``: enemy and own army supply at each one. Returns those to
        stay away from; none if there is nowhere else to go."""
        for tag, (enemy, own) in bases.items():
            if enemy >= DANGER_SUPPLY and enemy > own:
                self._until[tag] = now + STAY_AWAY_SECONDS
        self._until = {t: until for t, until in self._until.items() if t in bases and until > now}
        return set(self._until) if len(self._until) < len(bases) else set()
