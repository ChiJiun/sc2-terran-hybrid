"""How each kind of unit fights that the policy does not control.

One table says what a kind is like, and ``order`` lets every single unit decide
from its own position, health and reload. Pure logic with no ``sc2`` import.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, NamedTuple, Optional

from bot.common.unit_types import unit_type_name
from bot.micro.targeting import kind_of

Point = tuple[float, float]


class Craft(NamedTuple):
    ground: float
    """Range against ground units, 0 if it has none..."""
    air: float
    """...and against flyers."""
    damage: float
    bonus: float = 0.0
    against: str = ""
    """``bonus`` is added against "light" or "armored" units."""
    kites: bool = False
    """Backs off while it reloads from whoever has the shorter range."""
    flame: float = 0.0
    """Half the angle, in degrees, in which a shot hits everyone in range."""


CRAFT: dict[str, Craft] = {
    "HELLION": Craft(5, 0, 8, 6, "light", kites=True, flame=3),
    "HELLIONTANK": Craft(2, 0, 18, 0, "light", flame=22),
    "SIEGETANK": Craft(7, 0, 15, 10, "armored", kites=True),
    "THOR": Craft(7, 10, 60),
    "THORAP": Craft(7, 11, 60),
    "VIKINGFIGHTER": Craft(0, 9, 20, 8, "armored", kites=True),
}

PROVEN = frozenset({"HELLION", "VIKINGFIGHTER"})
"""Lost far less than on a plain attack-move, in the same small fights. Tanks
and Hellbats did no better and Thors worse, so those are left to the game."""

LIGHT = frozenset({
    "ZEALOT", "SENTRY", "ADEPT", "HIGHTEMPLAR", "DARKTEMPLAR", "OBSERVER", "PHOENIX", "INTERCEPTOR", "PROBE",
    "ZERGLING", "HYDRALISK", "MUTALISK", "BROODLING", "LOCUSTMP", "DRONE",
    "MARINE", "REAPER", "GHOST", "HELLION", "HELLIONTANK", "WIDOWMINE", "BANSHEE", "SCV",
})

ALARM = 1.5
"""How far outside an enemy's range a unit that kites already backs off."""
STEP = 3.0
_TURNS = tuple(math.radians(a) for a in (0, 40, -40, 80, -80))


class Order(NamedTuple):
    target: Optional[object] = None
    """Shoot this..."""
    spot: Optional[Point] = None
    """...or walk here. Neither: nothing in reach and nothing to run from."""


def _gap(a, b) -> float:
    """Between the edges of two units."""
    return math.dist(tuple(a.position), tuple(b.position)) - float(a.radius) - float(b.radius)


def reach(craft: Craft, enemy) -> float:
    if unit_type_name(enemy).upper() == "COLOSSUS":
        return max(craft.air, craft.ground)
    return craft.air if enemy.is_flying else craft.ground


def danger(enemy, flies: bool) -> float:
    """From how far ``enemy`` hurts a unit that ``flies`` or does not."""
    kind = kind_of(enemy)
    if not flies or unit_type_name(enemy).upper() == "CARRIER":  # its own weapon is not in the data
        return kind.reach
    return float(enemy.air_range)


def worth(craft: Craft, enemy) -> float:
    """Value destroyed per shot."""
    kind = kind_of(enemy)
    hurt = craft.damage
    if craft.against == "light" and unit_type_name(enemy).upper() in LIGHT:
        hurt += craft.bonus
    if craft.against == "armored" and kind.armored:
        hurt += craft.bonus
    left = max(1.0, float(enemy.health) + float(enemy.shield))
    # What it has left is all a shot can take.
    return min(1.0, max(0.5, hurt - kind.armor) / left) * kind.value


def order(
    unit, enemies: Iterable, walkable: Callable[[float, float], bool], prey: Optional[Iterable] = None,
    frames: float = 4.0, in_bounds: Optional[Callable[[float, float], bool]] = None,
) -> Order:
    """What ``unit`` does in a fight, or an empty order if it has to go nearer.
    It shoots only at ``prey``, if given, and looks out for all ``enemies``.
    ``frames`` is how long until it is asked again."""
    craft = CRAFT[unit_type_name(unit).upper()]
    enemies = list(enemies)
    if craft.kites and float(unit.weapon_cooldown) > frames + 1.0:
        spot = _back_off(unit, craft, enemies, walkable, in_bounds=in_bounds)
        if spot is not None:
            return Order(spot=spot)
    near = [e for e in (enemies if prey is None else prey) if 0.0 < reach(craft, e) and _gap(unit, e) <= reach(craft, e)]
    if not near:
        return Order()
    for e in near:
        if e.tag == unit.order_target:
            return Order(target=e)  # aiming takes time, and a new target starts it over
    return Order(target=max(near, key=lambda e: (_burns(unit, craft, e, near), -_gap(unit, e), -e.tag)))


def _burns(unit, craft: Craft, target, near: list) -> float:
    """What a shot at ``target`` destroys, with all that stand in its flame."""
    if not craft.flame:
        return worth(craft, target)
    x, y = unit.position
    aim = math.atan2(target.position[1] - y, target.position[0] - x)
    total = 0.0
    for e in near:
        off = math.remainder(math.atan2(e.position[1] - y, e.position[0] - x) - aim, math.tau)
        wide = math.radians(craft.flame) + math.atan2(float(e.radius), max(0.1, math.dist((x, y), tuple(e.position))))
        if e is target or abs(off) <= wide:
            total += worth(craft, e)
    return total


def _back_off(unit, craft: Craft, enemies: list, walkable, in_bounds=None) -> Optional[Point]:
    flies = bool(unit.is_flying)
    own = craft.air if flies else craft.ground
    x, y = float(unit.position[0]), float(unit.position[1])
    dx = dy = 0.0
    room = STEP
    for e in enemies:
        theirs, gap = danger(e, flies), _gap(unit, e)
        # Who outranges it is no longer outrun by a step back.
        if theirs <= 0.0 or theirs >= own or gap > theirs + ALARM:
            continue
        room = min(room, own - gap)  # stay near enough for the next shot
        away = math.dist((x, y), tuple(e.position)) or 1.0
        weight = 1.0 / max(0.5, gap)
        dx += (x - float(e.position[0])) / away * weight
        dy += (y - float(e.position[1])) / away * weight
    length = math.hypot(dx, dy)
    if length < 1e-6 or room < 0.5:
        return None
    heading = math.atan2(dy, dx)
    for turn in _TURNS:
        spot = (x + room * math.cos(heading + turn), y + room * math.sin(heading + turn))
        if flies:
            if in_bounds is None or in_bounds(*spot):
                return spot
        elif walkable(*spot):
            return spot
    return None
