"""Egocentric observation encoder for the RL micro policy.

The encoder turns the game state around one combat unit into a fixed-length
vector. It is intentionally free of any ``sc2`` import so it can be verified
without a StarCraft II installation, and -- more importantly -- so that the
*exact same code* runs during Colab training and during a ladder match. A
mismatch between training and deployment observations is the single most common
way a hybrid bot silently regresses, so we remove the possibility by
construction rather than by discipline.

Layout (112 dims)
----------------
======  =====================================================  ====
slice   contents                                               dims
======  =====================================================  ====
0:5     self: hp, cooldown, stimmed, offset-to-centroid (x,y)     5
5:40    5 nearest allies x (dx, dy, hp, bucket one-hot[4])       35
40:80   5 nearest enemies x (dx, dy, hp, one-hot[4], aiming)     40
80:83   global: own supply ratio, enemy supply ratio, time        3
83:112  tactics: what kind of units these are, see below         29
======  =====================================================  ====

The tactics block was added later and sits at the end, so that a policy trained
on the first 83 numbers still reads them unchanged (``OnnxPolicy`` cuts the
vector to what the model expects). The buckets above cannot tell a Colossus from
a Stalker; this block can::

    own reach (1)
    5 nearest enemies x (its reach, splash, worth shooting, in my reach)  (20)
    nearest splash attacker: dx, dy, within the alert distance            (3)
    best target: dx, dy, exists                                          (3)
    nearest ally at close scale: dx, dy                                  (2)

All positions are expressed relative to the observing unit and divided by
``VISION_RADIUS``, then clipped to [-1, 1]. Absent neighbour slots are all-zero;
because a present neighbour always carries exactly one 1.0 in its one-hot, an
all-zero slot is unambiguously "nobody there".
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

from bot.common.unit_types import (
    NUM_BUCKETS,
    UnitView,
    Vec2,
    bucket_one_hot,
    centroid,
    classify,
    unit_type_name,
)
from bot.micro.targeting import SPLASH_ALERT, best_target, in_reach, kind_of, own_reach, worth

# --- layout constants -----------------------------------------------------
NUM_ALLY_SLOTS = 5
NUM_ENEMY_SLOTS = 5

SELF_DIMS = 5
ALLY_DIMS = 3 + NUM_BUCKETS  # dx, dy, hp + one-hot
ENEMY_DIMS = 4 + NUM_BUCKETS  # dx, dy, hp, aiming_at_me + one-hot
GLOBAL_DIMS = 3
TACTIC_ENEMY_DIMS = 4
TACTIC_DIMS = 1 + NUM_ENEMY_SLOTS * TACTIC_ENEMY_DIMS + 3 + 3 + 2
SELF_UNIT_KINDS: tuple[str, ...] = (
    "MARINE",
    "MARAUDER",
    "VIKINGFIGHTER",
    "HELLION",
    "HELLIONTANK",
    "THOR",
    "MEDIVAC",
)
UNIT_DIMS = len(SELF_UNIT_KINDS) + 1 + 2  # 8-way unit one-hot + is_flying + can_attack_air

OBS_DIM = (
    SELF_DIMS
    + NUM_ALLY_SLOTS * ALLY_DIMS
    + NUM_ENEMY_SLOTS * ENEMY_DIMS
    + GLOBAL_DIMS
    + TACTIC_DIMS
    + UNIT_DIMS
)
assert OBS_DIM == 122, f"observation layout drifted: {OBS_DIM} != 122"

SELF_SLICE = slice(0, SELF_DIMS)
ALLY_SLICE = slice(SELF_DIMS, SELF_DIMS + NUM_ALLY_SLOTS * ALLY_DIMS)
ENEMY_SLICE = slice(ALLY_SLICE.stop, ALLY_SLICE.stop + NUM_ENEMY_SLOTS * ENEMY_DIMS)
GLOBAL_SLICE = slice(ENEMY_SLICE.stop, ENEMY_SLICE.stop + GLOBAL_DIMS)
TACTIC_SLICE = slice(GLOBAL_SLICE.stop, GLOBAL_SLICE.stop + TACTIC_DIMS)
UNIT_SLICE = slice(TACTIC_SLICE.stop, OBS_DIM)

# --- normalisation constants ---------------------------------------------
VISION_RADIUS = 12.0
"""Game units. Roughly Marine sight range; neighbours beyond this are clipped."""

MAX_WEAPON_COOLDOWN = 25.0
"""Game frames. Longest relevant Terran reload, used to squash cooldown to [0,1]."""

MAX_REACH = 13.0
WORTH_SCALE = 20.0
"""Value per shot of a Marine on a fresh Baneling is about 15."""
CLOSE_RADIUS = 3.0
"""Scale for the nearest ally, whose distance matters in tenths."""

MAX_ENGAGEMENT_SECONDS = 60.0
"""Episodes are short by design; this only has to bound the time feature."""


def _clip(value: float, low: float, high: float) -> float:
    """Scalar clamp. ``np.clip`` on a Python float costs tens of microseconds in
    dispatch overhead, and the encoder clamps some thirty values per unit per
    step -- it was most of the encoder's run time."""
    return low if value < low else high if value > high else value


def health_fraction(unit: UnitView) -> float:
    """Combined health+shield fraction in [0, 1].

    Shields are folded in so the same encoder describes Protoss opponents
    without a separate feature; ``max`` guards against division by zero for
    unit types that report no health (which should not happen for combat units
    but does happen for some placeholder/egg types).
    """
    cur = float(getattr(unit, "health", 0.0)) + float(getattr(unit, "shield", 0.0))
    top = float(getattr(unit, "health_max", 0.0)) + float(getattr(unit, "shield_max", 0.0))
    if top <= 0.0:
        return 0.0
    return _clip(cur / top, 0.0, 1.0)


def _is_stimmed(unit: UnitView) -> float:
    """1.0 when the unit is under Stimpack.

    python-sc2 exposes buffs as ``unit.buffs`` (a set of ``BuffId``). We accept
    either that or a plain ``has_buff_stim`` bool so tests need no BuffId
    import, and so a python-sc2 API change degrades to 0.0 instead of crashing.
    """
    flag = getattr(unit, "has_buff_stim", None)
    if flag is not None:
        return 1.0 if flag else 0.0
    buffs = getattr(unit, "buffs", None) or ()
    for b in buffs:
        if "STIM" in str(getattr(b, "name", b)).upper():
            return 1.0
    return 0.0


def is_stimmed(unit: UnitView) -> bool:
    """Whether the unit is currently under Stimpack. Public form of the
    observation feature, shared with the action mask so the two cannot disagree."""
    return _is_stimmed(unit) > 0.0


# Supply cost by unit type name. Only what differs from the fallback of 1.0 has
# to be listed; the table exists so that the strength-ratio feature means the
# same thing in training (which has no game-data table to ask) as on the ladder,
# where the bot reports real supply. Before this the trainer passed raw unit
# counts, which undercounts every Marauder by half.
_SUPPLY_COST = {
    "ZERGLING": 0.5, "BANELING": 0.5,
    "MARAUDER": 2.0, "GHOST": 2.0, "HELLION": 2.0, "HELLIONTANK": 2.0, "WIDOWMINE": 2.0,
    "WIDOWMINEBURROWED": 2.0, "VIKINGFIGHTER": 2.0, "VIKINGASSAULT": 2.0, "MEDIVAC": 2.0,
    "RAVEN": 2.0, "CYCLONE": 3.0, "SIEGETANK": 3.0, "SIEGETANKSIEGED": 3.0, "LIBERATOR": 3.0,
    "LIBERATORAG": 3.0, "BANSHEE": 3.0, "THOR": 6.0, "THORAP": 6.0, "BATTLECRUISER": 6.0,
    "ROACH": 2.0, "ROACHBURROWED": 2.0, "HYDRALISK": 2.0, "QUEEN": 2.0, "INFESTOR": 2.0,
    "MUTALISK": 2.0, "CORRUPTOR": 2.0, "RAVAGER": 3.0, "LURKERMP": 3.0, "LURKERMPBURROWED": 3.0,
    "SWARMHOSTMP": 3.0, "VIPER": 3.0, "BROODLORD": 4.0, "ULTRALISK": 6.0,
    "ZEALOT": 2.0, "STALKER": 2.0, "SENTRY": 2.0, "ADEPT": 2.0, "HIGHTEMPLAR": 2.0,
    "DARKTEMPLAR": 2.0, "PHOENIX": 2.0, "IMMORTAL": 4.0, "ARCHON": 4.0, "VOIDRAY": 4.0,
    "DISRUPTOR": 4.0, "ORACLE": 3.0, "COLOSSUS": 6.0, "CARRIER": 6.0, "TEMPEST": 5.0,
    "OVERLORD": 0.0, "OVERSEER": 0.0, "LARVA": 0.0, "EGG": 0.0, "INTERCEPTOR": 0.0, "MULE": 0.0,
}


def army_supply(units: Iterable[UnitView]) -> float:
    """Supply cost of ``units``; the value to pass as ``own_supply``/``enemy_supply``."""
    return float(sum(_SUPPLY_COST.get(unit_type_name(u).upper(), 1.0) for u in units))


def _rel(target: Vec2, origin: Vec2) -> tuple[float, float]:
    """Offset from ``origin`` to ``target``, scaled by vision and clipped."""
    dx = (float(target.x) - float(origin.x)) / VISION_RADIUS
    dy = (float(target.y) - float(origin.y)) / VISION_RADIUS
    return _clip(dx, -1.0, 1.0), _clip(dy, -1.0, 1.0)


def _pos(unit: UnitView) -> Vec2:
    p = unit.position
    return Vec2(float(p.x), float(p.y))


def _sq_dist(a: Vec2, b: Vec2) -> float:
    dx, dy = a.x - b.x, a.y - b.y
    return dx * dx + dy * dy


def nearest(
    origin: Vec2,
    units: Iterable[UnitView],
    k: int,
    *,
    exclude_tag: Optional[int] = None,
) -> list[UnitView]:
    """The ``k`` units closest to ``origin``, nearest first.

    Ties are broken by ``tag`` so the ordering is deterministic. Non-determinism
    here would make training runs unreproducible and mask bugs, so it is worth
    the extra sort key.
    """
    pool = [u for u in units if exclude_tag is None or u.tag != exclude_tag]
    pool.sort(key=lambda u: (_sq_dist(origin, _pos(u)), u.tag))
    return pool[:k]


def encode_unit(
    unit: UnitView,
    allies: Sequence[UnitView],
    enemies: Sequence[UnitView],
    *,
    own_supply: float = 0.0,
    enemy_supply: float = 0.0,
    engagement_seconds: float = 0.0,
    enemy_targets: Optional[dict] = None,
) -> np.ndarray:
    """Encode the world from ``unit``'s point of view.

    Parameters
    ----------
    unit
        The observing unit. Must also appear in ``allies``; it is excluded from
        its own neighbour slots by tag.
    allies, enemies
        Full unit lists. Only the nearest ``NUM_*_SLOTS`` of each are encoded.
    own_supply, enemy_supply
        Army supply on each side, used for the global strength ratio. Passing
        zeros yields a neutral 0.5 ratio rather than a divide-by-zero.
    engagement_seconds
        Seconds since the engagement started, normalised and clipped.
    enemy_targets
        Optional ``{enemy_tag: target_tag}`` map. When an enemy is currently
        ordered onto ``unit``, its ``aiming_at_me`` flag is set. This is the
        feature that lets the policy learn to pull a focused unit out of range,
        so it is worth threading through even though it costs a dict lookup.
    """
    out = np.zeros(OBS_DIM, dtype=np.float32)
    origin = _pos(unit)

    # --- self block ---
    army_centroid = centroid(allies) if allies else origin
    cd = float(getattr(unit, "weapon_cooldown", 0.0))
    off_x, off_y = _rel(army_centroid, origin)
    out[0] = health_fraction(unit)
    out[1] = _clip(cd / MAX_WEAPON_COOLDOWN, 0.0, 1.0)
    out[2] = _is_stimmed(unit)
    out[3] = off_x
    out[4] = off_y

    # --- ally block ---
    base = ALLY_SLICE.start
    near_allies = nearest(origin, allies, NUM_ALLY_SLOTS, exclude_tag=unit.tag)
    for i, ally in enumerate(near_allies):
        o = base + i * ALLY_DIMS
        dx, dy = _rel(_pos(ally), origin)
        out[o] = dx
        out[o + 1] = dy
        out[o + 2] = health_fraction(ally)
        oh = bucket_one_hot(classify(unit_type_name(ally), is_flying=bool(ally.is_flying)))
        out[o + 3 : o + 3 + NUM_BUCKETS] = oh

    # --- enemy block ---
    base = ENEMY_SLICE.start
    targets = enemy_targets or {}
    near_enemies = nearest(origin, enemies, NUM_ENEMY_SLOTS)
    for i, foe in enumerate(near_enemies):
        o = base + i * ENEMY_DIMS
        dx, dy = _rel(_pos(foe), origin)
        out[o] = dx
        out[o + 1] = dy
        out[o + 2] = health_fraction(foe)
        oh = bucket_one_hot(classify(unit_type_name(foe), is_flying=bool(foe.is_flying)))
        out[o + 3 : o + 3 + NUM_BUCKETS] = oh
        out[o + 3 + NUM_BUCKETS] = 1.0 if targets.get(foe.tag) == unit.tag else 0.0

    # --- global block ---
    total = float(own_supply) + float(enemy_supply)
    ratio = 0.5 if total <= 0.0 else float(own_supply) / total
    out[GLOBAL_SLICE.start] = ratio
    out[GLOBAL_SLICE.start + 1] = 1.0 - ratio
    out[GLOBAL_SLICE.start + 2] = _clip(
        float(engagement_seconds) / MAX_ENGAGEMENT_SECONDS, 0.0, 1.0
    )

    # --- tactics block ---
    base = TACTIC_SLICE.start
    out[base] = own_reach(unit) / MAX_REACH
    base += 1
    for i, foe in enumerate(near_enemies):
        o = base + i * TACTIC_ENEMY_DIMS
        kind = kind_of(foe)
        out[o] = _clip(kind.reach / MAX_REACH, 0.0, 1.0)
        out[o + 1] = 1.0 if kind.splash else 0.0
        out[o + 2] = _clip(worth(unit, foe) / WORTH_SCALE, 0.0, 1.0)
        out[o + 3] = 1.0 if in_reach(unit, foe) else 0.0
    base += NUM_ENEMY_SLOTS * TACTIC_ENEMY_DIMS
    # Looked for among all enemies: what splashes usually stands behind the
    # units that fill the five slots.
    splash = nearest(origin, (e for e in enemies if kind_of(e).splash), 1)
    if splash:
        spot = _pos(splash[0])
        out[base], out[base + 1] = _rel(spot, origin)
        out[base + 2] = 1.0 if _sq_dist(spot, origin) < SPLASH_ALERT * SPLASH_ALERT else 0.0
    base += 3
    target = best_target(unit, enemies)
    if target is not None:
        out[base], out[base + 1] = _rel(_pos(target), origin)
        out[base + 2] = 1.0
    base += 3
    if near_allies:
        spot = _pos(near_allies[0])
        out[base] = _clip((spot.x - origin.x) / CLOSE_RADIUS, -1.0, 1.0)
        out[base + 1] = _clip((spot.y - origin.y) / CLOSE_RADIUS, -1.0, 1.0)

    # --- self unit identity block (112:122) for unified multi-unit micro ---
    ubase = UNIT_SLICE.start
    uname = unit_type_name(unit).upper()
    if uname == "THORAP":
        uname = "THOR"
    try:
        uidx = SELF_UNIT_KINDS.index(uname)
    except ValueError:
        uidx = len(SELF_UNIT_KINDS)  # OTHER slot
    out[ubase + uidx] = 1.0
    out[ubase + len(SELF_UNIT_KINDS) + 1] = 1.0 if bool(getattr(unit, "is_flying", False)) else 0.0
    can_air = getattr(unit, "can_attack_air", None)
    if can_air is None:
        can_air = uname in ("MARINE", "VIKINGFIGHTER", "THOR")
    out[ubase + len(SELF_UNIT_KINDS) + 2] = 1.0 if can_air else 0.0
    return out


def encode_group(
    units: Sequence[UnitView],
    allies: Sequence[UnitView],
    enemies: Sequence[UnitView],
    **kwargs,
) -> np.ndarray:
    """Stack per-unit observations into ``(n_units, OBS_DIM)``.

    Returns an empty ``(0, OBS_DIM)`` array when ``units`` is empty so callers
    can feed the result straight into a batched policy without special-casing.
    """
    if not units:
        return np.zeros((0, OBS_DIM), dtype=np.float32)
    return np.stack([encode_unit(u, allies, enemies, **kwargs) for u in units])
