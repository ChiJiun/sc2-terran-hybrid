"""The game as numbers, for a model to judge. Pure logic, no ``sc2``."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from bot.macro.build_order import MacroPlanner, MacroState

_SCALES: dict[str, float] = {
    "game_seconds": 600, "minerals": 1000, "vespene": 500, "supply_used": 200, "workers": 60,
    "bases": 4, "bases_pending": 1, "bases_mined_out": 2, "barracks": 8, "barracks_pending": 3,
    "factories": 4, "starports": 2, "engineering_bays": 2, "armories": 2, "bunkers": 3,
    "army_supply": 100, "marines": 50, "marauders": 25, "medivacs": 8, "tanks": 10, "hellions": 15,
    "thors": 5, "vikings": 10, "stimpack_done": 1, "combat_shield_done": 1,
    "infantry_weapons_level": 3, "infantry_armor_level": 3, "vehicle_weapons_level": 3,
    "enemy_army_supply_seen": 100, "enemy_army_supply_known": 100, "enemy_army_unseen_seconds": 120,
    "enemy_in_our_base": 1, "base_threat_supply": 30, "cloak_tech_seen": 1, "enemy_viking_tech": 1,
    "proxies": 4, "proxy_guns": 4, "army_value_lost": 5000, "value_killed": 5000,
}
_OPENINGS = ("UNKNOWN", "ECONOMIC", "RUSH", "PROXY")
_RACES = ("Terran", "Protoss", "Zerg")
FEATURES: tuple[str, ...] = (
    *_SCALES,
    "enemy_armored", "enemy_air", "enemy_other",
    *(f"reads_{o.lower()}" for o in _OPENINGS),
    *(f"against_{r.lower()}" for r in _RACES),
    "distance", "attacking", "rush_active", "makes_tanks", "makes_mech", "in_opening",
)


def features(s: "MacroState", planner: "MacroPlanner", race: str, distance: float) -> np.ndarray:
    """The game as the model sees it. ``distance`` is between the two mains."""
    c = s.enemy_composition
    row = [float(getattr(s, name)) / scale for name, scale in _SCALES.items()]
    row += [c.armored / 50, c.air / 50, c.other / 50]
    row += [float(s.enemy_opening.name == o) for o in _OPENINGS]
    row += [float(race == r) for r in _RACES]
    row += [
        distance / 150, float(planner.attacking), float(planner.rush_active),
        float(planner.cfg.max_tanks > 0), float(planner.is_mech),
        float(planner.cfg.until_seconds < math.inf),
    ]
    return np.clip(np.array(row, dtype=np.float32), 0.0, 3.0)
