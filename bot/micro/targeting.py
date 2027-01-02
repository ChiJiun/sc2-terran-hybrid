"""Which enemy is worth shooting, and when to step out of a splash.

Pure logic with no ``sc2`` import. It is used in four places that have to agree:
the observation encoder (what the policy is told), the dispatcher (what
``ATTACK_BEST`` means), the teacher the policy imitates, and the tests.

Measured against Protoss armies the trained model of the time beat in a third
of the fights, these two habits together took it to four fifths; choosing
targets by *walking* to them made it worse, so only enemies already in reach
are ever preferred over the nearest one.
"""

from __future__ import annotations

from typing import Iterable, NamedTuple, Optional, Sequence

from bot.common.unit_types import UnitView, unit_type_name
from bot.micro.actions import MicroAction, compass


class Kind(NamedTuple):
    value: float
    """Minerals plus gas: what killing it takes away from the opponent."""
    armor: float
    armored: bool
    reach: float
    """Longest range at which it hurts ground units; 0 when it cannot."""
    splash: bool = False
    air: bool = False


def _k(value, armor, armored, reach, splash=False, air=False) -> Kind:
    return Kind(float(value), float(armor), bool(armored), float(reach), splash, air)


# Read from the game's own unit data (4.10), except the reaches of units whose
# attack is a spell or a spawned unit, which the data lists as unarmed.
KINDS: dict[str, Kind] = {
    # Protoss
    "ZEALOT": _k(100, 1, 0, 0.1), "STALKER": _k(175, 1, 1, 6), "SENTRY": _k(150, 1, 0, 5),
    "ADEPT": _k(125, 1, 0, 4), "HIGHTEMPLAR": _k(200, 0, 0, 9), "DARKTEMPLAR": _k(250, 1, 0, 0.1),
    "ARCHON": _k(450, 0, 0, 3, True), "IMMORTAL": _k(375, 1, 1, 6),
    "COLOSSUS": _k(500, 1, 1, 9, True), "DISRUPTOR": _k(300, 1, 1, 9, True),
    "OBSERVER": _k(100, 0, 0, 0, air=True), "WARPPRISM": _k(200, 0, 1, 0, air=True),
    "PHOENIX": _k(250, 0, 0, 4, air=True), "VOIDRAY": _k(400, 0, 1, 6, air=True),
    "ORACLE": _k(300, 0, 1, 4, air=True), "TEMPEST": _k(425, 2, 1, 10, air=True),
    "CARRIER": _k(600, 2, 1, 8, air=True), "MOTHERSHIP": _k(800, 2, 1, 7, air=True),
    "INTERCEPTOR": _k(15, 0, 0, 2, air=True),
    # Zerg
    "ZERGLING": _k(25, 0, 0, 0.1), "BANELING": _k(75, 0, 0, 0.25, True), "QUEEN": _k(150, 1, 0, 5),
    "ROACH": _k(100, 1, 1, 4), "RAVAGER": _k(200, 1, 0, 6), "HYDRALISK": _k(150, 0, 0, 5),
    "LURKERMP": _k(300, 1, 1, 0), "LURKERMPBURROWED": _k(300, 1, 1, 9, True),
    "MUTALISK": _k(200, 0, 0, 3, air=True), "CORRUPTOR": _k(250, 2, 1, 0, air=True),
    "BROODLORD": _k(550, 1, 1, 10, air=True), "BROODLING": _k(5, 0, 0, 0.1),
    "INFESTOR": _k(250, 0, 1, 9), "SWARMHOSTMP": _k(175, 1, 1, 0), "LOCUSTMP": _k(10, 0, 0, 3),
    "VIPER": _k(300, 1, 1, 9, air=True), "ULTRALISK": _k(500, 2, 1, 1, True),
    # Terran
    "MARINE": _k(50, 0, 0, 5), "MARAUDER": _k(125, 1, 1, 6), "REAPER": _k(100, 0, 0, 5),
    "GHOST": _k(275, 0, 0, 6), "HELLION": _k(100, 0, 0, 5, True), "HELLIONTANK": _k(100, 0, 0, 2, True),
    "WIDOWMINE": _k(100, 0, 0, 0), "WIDOWMINEBURROWED": _k(100, 0, 0, 5, True),
    "SIEGETANK": _k(275, 1, 1, 7), "SIEGETANKSIEGED": _k(275, 1, 1, 13, True),
    "CYCLONE": _k(250, 1, 1, 5), "THOR": _k(500, 1, 1, 7), "THORAP": _k(500, 1, 1, 7),
    "VIKINGFIGHTER": _k(225, 0, 1, 0, air=True), "VIKINGASSAULT": _k(225, 0, 1, 6),
    "MEDIVAC": _k(200, 1, 1, 0, air=True), "LIBERATOR": _k(300, 0, 1, 0, air=True),
    "LIBERATORAG": _k(300, 0, 1, 10, air=True), "BANSHEE": _k(250, 0, 0, 6, air=True),
    "RAVEN": _k(300, 1, 0, 0, air=True), "BATTLECRUISER": _k(700, 3, 1, 6, air=True),
    # Workers are worth less than the soldiers standing among them.
    "SCV": _k(25, 0, 0, 0.1), "PROBE": _k(25, 0, 0, 0.1), "DRONE": _k(25, 0, 0, 0.1),
    "OVERLORD": _k(20, 0, 1, 0, air=True), "OVERSEER": _k(100, 1, 1, 0, air=True),
}
UNKNOWN = _k(100, 1, 1, 0)

OWN_REACH = {
    "MARINE": 5.0,
    "MARAUDER": 6.0,
    "VIKINGFIGHTER": 9.0,
    "VIKINGASSAULT": 6.0,
    "HELLION": 5.0,
    "HELLIONTANK": 2.0,
    "THOR": 7.0,
    "THORAP": 7.0,
    "SIEGETANK": 7.0,
    "MEDIVAC": 4.0,
    "SCV": 0.1,
}
DEFAULT_REACH = 5.0
DEFAULT_RADIUS = 0.375
REACH_SLACK = 0.5
"""An enemy half a step out of range still counts: it costs no real walk."""

SPLASH_ALERT = 11.0
"""How near a splash attacker has to be for bunching up to be dangerous."""
CROWDED = 1.3
"""Centre to centre. Marines standing shoulder to shoulder are 0.75 apart."""
STEP_COOLDOWN = 6.0
"""Frames of reload left that a step aside may use without costing a shot."""

OUTRANGED = (2.0, 4.5)
"""Reach of the shooters a unit walks away from while it reloads: more than
melee, which the model already steps back from, and less than a Marine's own.
Against an equal reach (Hydralisks, Marines) it won no more fights, rather fewer."""
KEEP_AWAY = 6.0
"""How far from those it wants to be, centre to centre. At 4 a squad won 42% of
its fights against Roaches, at 6 it won 95% and more (every 4 frames, 40 fights)."""

STEP_ASIDE_FROM = frozenset({"COLOSSUS", "ARCHON", "DISRUPTOR"})
"""Splash attackers it was measured to pay to spread against."""


def kind_of(unit) -> Kind:
    return KINDS.get(unit_type_name(unit).upper(), UNKNOWN)


def _radius(unit) -> float:
    return float(getattr(unit, "radius", DEFAULT_RADIUS))


def _dist(a, b) -> float:
    dx = float(a.position.x) - float(b.position.x)
    dy = float(a.position.y) - float(b.position.y)
    return (dx * dx + dy * dy) ** 0.5


def own_reach(unit) -> float:
    return OWN_REACH.get(unit_type_name(unit).upper(), DEFAULT_REACH)


def in_reach(unit, enemy, *, slack: float = REACH_SLACK) -> bool:
    return _dist(unit, enemy) <= own_reach(unit) + _radius(unit) + _radius(enemy) + slack


def damage_to(unit, enemy) -> float:
    """What one shot of ``unit`` does to ``enemy``; 0 when it cannot hit it."""
    kind = kind_of(enemy)
    uname = unit_type_name(unit).upper()
    ename = unit_type_name(enemy).upper()
    is_air = kind.air or bool(getattr(enemy, "is_flying", False))
    if uname == "MARAUDER":
        if is_air:
            return 0.0
        return max(0.5, (20.0 if kind.armored else 10.0) - kind.armor)
    if uname == "VIKINGFIGHTER":
        if not is_air and ename != "COLOSSUS":
            return 0.0
        return 2.0 * max(0.5, (14.0 if kind.armored else 10.0) - kind.armor)
    if uname == "HELLION":
        if is_air:
            return 0.0
        return max(0.5, (8.0 if kind.armored else 14.0) - kind.armor)
    if uname == "HELLIONTANK":
        if is_air:
            return 0.0
        return max(0.5, (18.0 if kind.armored else 30.0) - kind.armor)
    if uname in ("THOR", "THORAP"):
        if is_air:
            return 4.0 * max(0.5, (6.0 if kind.armored else 12.0) - kind.armor)
        return 2.0 * max(0.5, 30.0 - kind.armor)
    if uname == "MEDIVAC":
        return 0.0
    return max(0.5, 6.0 - kind.armor)


def worth(unit, enemy) -> float:
    """Value destroyed per shot: price times the share of its health one shot takes."""
    left = float(getattr(enemy, "health", 0.0)) + float(getattr(enemy, "shield", 0.0))
    return damage_to(unit, enemy) * kind_of(enemy).value / max(1.0, left)


def best_target(unit, enemies: Iterable[UnitView]) -> Optional[UnitView]:
    """The enemy in reach most worth shooting, else the nearest one it can hit."""
    best, best_key = None, None
    near, near_key = None, None
    any_near, any_key = None, None
    for e in enemies:
        d = _dist(unit, e)
        if any_key is None or (d, e.tag) < any_key:
            any_near, any_key = e, (d, e.tag)
        gain = worth(unit, e)
        if gain <= 0.0:
            continue
        if near_key is None or (d, e.tag) < near_key:
            near, near_key = e, (d, e.tag)
        if d <= own_reach(unit) + _radius(unit) + _radius(e) + REACH_SLACK:
            key = (-gain, e.tag)
            if best_key is None or key < best_key:
                best, best_key = e, key
    return best or near or any_near


def sharpen(
    units: Sequence[UnitView], enemies: Sequence[UnitView], actions: Sequence[int]
) -> list[int]:
    """``actions`` with the two habits added.

    Attacks pick their target by worth, and a unit that is reloading next to
    another one while a splash attacker is near takes a step away from it.
    Moves, Stim, retreat and hold are left as they were.
    """
    attacks = (int(MicroAction.ATTACK_NEAREST), int(MicroAction.ATTACK_WEAKEST), int(MicroAction.ATTACK_BEST))
    splash = [e for e in enemies if unit_type_name(e).upper() in STEP_ASIDE_FROM]
    out = []
    for unit, action in zip(units, actions):
        action = int(action)
        if action in attacks:
            action = int(MicroAction.ATTACK_BEST)
            if (
                splash
                and float(getattr(unit, "weapon_cooldown", 0.0)) >= STEP_COOLDOWN
                and any(_dist(unit, e) < SPLASH_ALERT for e in splash)
            ):
                action = _step_aside(unit, units, action)
        out.append(action)
    return out


def keep_range(
    units: Sequence[UnitView], enemies: Sequence[UnitView], actions: Sequence[int]
) -> list[int]:
    """``actions``, but whoever would shoot while reloading backs off from a
    short-ranged shooter instead. An enemy that has to walk does not fire."""
    attacks = (int(MicroAction.ATTACK_NEAREST), int(MicroAction.ATTACK_WEAKEST), int(MicroAction.ATTACK_BEST))
    out = []
    for unit, action in zip(units, actions):
        action = int(action)
        if action in attacks and enemies and float(getattr(unit, "weapon_cooldown", 0.0)) > 0.0:
            foe = min(enemies, key=lambda e: (_dist(unit, e), e.tag))
            low, high = OUTRANGED
            if low <= kind_of(foe).reach <= high and _dist(unit, foe) <= KEEP_AWAY:
                action = compass(
                    float(unit.position.x) - float(foe.position.x),
                    float(unit.position.y) - float(foe.position.y),
                )
        out.append(action)
    return out


def _step_aside(unit, units, action: int) -> int:
    close, gap = None, CROWDED
    for other in units:
        if other.tag != unit.tag:
            d = _dist(unit, other)
            if 0.0 < d < gap:
                close, gap = other, d
    if close is None:
        return action
    return compass(
        float(unit.position.x) - float(close.position.x),
        float(unit.position.y) - float(close.position.y),
    )
