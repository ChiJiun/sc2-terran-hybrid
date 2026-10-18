"""Egocentric observation encoder for the RL micro policy.

The encoder turns the game state around one combat unit into a fixed-length
vector. It is intentionally free of any ``sc2`` import so it can be verified
without a StarCraft II installation, and -- more importantly -- so that the
*exact same code* runs during Colab training and during a ladder match. A
mismatch between training and deployment observations is the single most common
way a hybrid bot silently regresses, so we remove the possibility by
construction rather than by discipline.

Layout (83 dims)
----------------
======  =====================================================  ====
slice   contents                                               dims
======  =====================================================  ====
0:5     self: hp, cooldown, stimmed, offset-to-centroid (x,y)     5
5:40    5 nearest allies x (dx, dy, hp, bucket one-hot[4])       35
40:80   5 nearest enemies x (dx, dy, hp, one-hot[4], aiming)     40
80:83   global: own supply ratio, enemy supply ratio, time        3
======  =====================================================  ====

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

# --- layout constants -----------------------------------------------------
NUM_ALLY_SLOTS = 5
NUM_ENEMY_SLOTS = 5

SELF_DIMS = 5
ALLY_DIMS = 3 + NUM_BUCKETS  # dx, dy, hp + one-hot
ENEMY_DIMS = 4 + NUM_BUCKETS  # dx, dy, hp, aiming_at_me + one-hot
GLOBAL_DIMS = 3

OBS_DIM = (
    SELF_DIMS
    + NUM_ALLY_SLOTS * ALLY_DIMS
    + NUM_ENEMY_SLOTS * ENEMY_DIMS
    + GLOBAL_DIMS
)
assert OBS_DIM == 83, f"observation layout drifted: {OBS_DIM} != 83"

SELF_SLICE = slice(0, SELF_DIMS)
ALLY_SLICE = slice(SELF_DIMS, SELF_DIMS + NUM_ALLY_SLOTS * ALLY_DIMS)
ENEMY_SLICE = slice(ALLY_SLICE.stop, ALLY_SLICE.stop + NUM_ENEMY_SLOTS * ENEMY_DIMS)
GLOBAL_SLICE = slice(ENEMY_SLICE.stop, OBS_DIM)

# --- normalisation constants ---------------------------------------------
VISION_RADIUS = 12.0
"""Game units. Roughly Marine sight range; neighbours beyond this are clipped."""

MAX_WEAPON_COOLDOWN = 25.0
"""Game frames. Longest relevant Terran reload, used to squash cooldown to [0,1]."""

MAX_ENGAGEMENT_SECONDS = 60.0
"""Episodes are short by design; this only has to bound the time feature."""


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
    return float(np.clip(cur / top, 0.0, 1.0))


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


def _rel(target: Vec2, origin: Vec2) -> tuple[float, float]:
    """Offset from ``origin`` to ``target``, scaled by vision and clipped."""
    dx = (float(target.x) - float(origin.x)) / VISION_RADIUS
    dy = (float(target.y) - float(origin.y)) / VISION_RADIUS
    return float(np.clip(dx, -1.0, 1.0)), float(np.clip(dy, -1.0, 1.0))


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
    out[1] = float(np.clip(cd / MAX_WEAPON_COOLDOWN, 0.0, 1.0))
    out[2] = _is_stimmed(unit)
    out[3] = off_x
    out[4] = off_y

    # --- ally block ---
    base = ALLY_SLICE.start
    for i, ally in enumerate(nearest(origin, allies, NUM_ALLY_SLOTS, exclude_tag=unit.tag)):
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
    for i, foe in enumerate(nearest(origin, enemies, NUM_ENEMY_SLOTS)):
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
    out[GLOBAL_SLICE.start + 2] = float(
        np.clip(engagement_seconds / MAX_ENGAGEMENT_SECONDS, 0.0, 1.0)
    )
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
