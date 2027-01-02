"""Discrete micro action space shared by training and the ladder bot.

Fourteen actions: eight compass moves, three targeting choices, Stimpack,
retreat, and hold. The set is deliberately small -- every extra action widens
the policy's output layer and slows convergence, and with only a few million
training steps available on Colab we cannot afford a wide head.

Translating an action id into an actual game order lives in
``bot/micro/dispatcher.py``; this module only defines the space and the
geometry, so it stays importable (and testable) without ``sc2``.
"""

from __future__ import annotations

import math
from enum import IntEnum

from bot.common.unit_types import Vec2

MOVE_STEP = 3.0
"""Game units per move command. Roughly one Marine stutter-step."""


class MicroAction(IntEnum):
    MOVE_N = 0
    MOVE_NE = 1
    MOVE_E = 2
    MOVE_SE = 3
    MOVE_S = 4
    MOVE_SW = 5
    MOVE_W = 6
    MOVE_NW = 7
    ATTACK_NEAREST = 8
    ATTACK_WEAKEST = 9
    STIM = 10
    RETREAT = 11
    HOLD = 12
    # New actions go at the end: a policy trained on fewer keeps its numbering.
    ATTACK_BEST = 13
    NO_OP = 14


ACTION_DIM = len(MicroAction)
assert ACTION_DIM == 15, f"action layout drifted: {ACTION_DIM} != 15"

MOVE_ACTIONS = tuple(range(MicroAction.MOVE_N, MicroAction.MOVE_NW + 1))

# Unit vectors for the eight compass directions, index-aligned with MOVE_ACTIONS.
# Built from angles so the diagonals are properly normalised -- using (1, 1)
# would make diagonal steps ~41% longer and bias the policy toward them.
_DIRECTIONS: tuple[Vec2, ...] = tuple(
    Vec2(round(math.sin(a), 12), round(math.cos(a), 12))
    for a in (i * math.pi / 4.0 for i in range(8))
)


def is_move(action: int) -> bool:
    return MicroAction.MOVE_N <= action <= MicroAction.MOVE_NW


def direction_of(action: int) -> Vec2:
    """Unit direction vector for a move action."""
    if not is_move(action):
        raise ValueError(f"{MicroAction(action).name} is not a move action")
    return _DIRECTIONS[int(action) - int(MicroAction.MOVE_N)]


# Compass sectors, ordered to match MicroAction.MOVE_*. Each move action covers
# a 45-degree sector; we pick the one whose centre is closest to the desired
# heading. Doing this with comparisons rather than atan2 keeps it exact at the
# axis-aligned cases that come up most often.
_SECTORS: tuple[tuple[float, float, int], ...] = (
    (0.0, 1.0, int(MicroAction.MOVE_N)),
    (0.7071067811865476, 0.7071067811865476, int(MicroAction.MOVE_NE)),
    (1.0, 0.0, int(MicroAction.MOVE_E)),
    (0.7071067811865476, -0.7071067811865476, int(MicroAction.MOVE_SE)),
    (0.0, -1.0, int(MicroAction.MOVE_S)),
    (-0.7071067811865476, -0.7071067811865476, int(MicroAction.MOVE_SW)),
    (-1.0, 0.0, int(MicroAction.MOVE_W)),
    (-0.7071067811865476, 0.7071067811865476, int(MicroAction.MOVE_NW)),
)


def compass(dx: float, dy: float) -> int:
    """Nearest of the eight move actions to the heading ``(dx, dy)``.

    A zero vector -- two units occupying the same point, which the engine does
    allow briefly -- falls back to HOLD rather than picking an arbitrary
    direction.
    """
    norm = (dx * dx + dy * dy) ** 0.5
    if norm == 0.0:
        return int(MicroAction.HOLD)
    ux, uy = dx / norm, dy / norm
    best, best_dot = int(MicroAction.HOLD), -2.0
    for sx, sy, action in _SECTORS:
        dot = ux * sx + uy * sy
        if dot > best_dot:
            best, best_dot = action, dot
    return best


def move_target(origin: Vec2, action: int, *, step: float = MOVE_STEP) -> Vec2:
    """Destination for a move action issued from ``origin``."""
    d = direction_of(action)
    return Vec2(origin.x + d.x * step, origin.y + d.y * step)


def legal_mask(
    *,
    has_enemies: bool,
    can_stim: bool,
    is_stimmed: bool,
    hp_fraction: float = 1.0,
) -> list[bool]:
    """Which actions make sense right now.

    Masking illegal actions is not cosmetic: without it the policy spends a
    large share of early training emitting ATTACK with no target, gets a flat
    reward, and learns nothing from those steps. Movement and HOLD are always
    legal so the mask can never be all-False.

    Stim is gated on ``can_stim`` (tech researched, unit type supports it, not
    already stimmed) and on having enough health that the 10 HP cost is not
    lethal -- a Marine below ~25% stimming itself to death is a real failure
    mode we exclude by construction rather than hoping the critic learns it.
    """
    mask = [True] * ACTION_DIM
    mask[MicroAction.ATTACK_NEAREST] = has_enemies
    mask[MicroAction.ATTACK_WEAKEST] = has_enemies
    mask[MicroAction.ATTACK_BEST] = has_enemies
    mask[MicroAction.STIM] = bool(can_stim) and not bool(is_stimmed) and hp_fraction > 0.25
    return mask


STIM_CAPABLE = frozenset({"MARINE", "MARAUDER"})
"""Unit types that have a Stimpack ability at all."""


def unit_mask(unit, *, can_stim: bool, has_enemies: bool = True) -> list[bool]:
    """``legal_mask`` for one live unit, reading its state off the unit itself.

    Training and the ladder bot used to build their masks separately, and they
    drifted: the trainer passed ``is_stimmed=False`` for every unit on every
    step while the bot passed the real buff, so the two sides disagreed about
    when STIM was legal. Deriving every per-unit input here, in the module both
    sides already share, leaves the caller only the one thing it genuinely
    knows -- whether Stimpack has been researched.
    """
    # Imported here rather than at module level so this module's import graph
    # stays a leaf for everything that only needs the action ids.
    from bot.common.unit_types import unit_type_name
    from bot.micro.encoder import health_fraction, is_stimmed

    capable = unit_type_name(unit).upper() in STIM_CAPABLE
    return legal_mask(
        has_enemies=has_enemies,
        can_stim=bool(can_stim) and capable,
        is_stimmed=is_stimmed(unit),
        hp_fraction=health_fraction(unit),
    )


def group_masks(units, *, can_stim: bool, has_enemies: bool = True) -> list[list[bool]]:
    """One mask row per unit, index-aligned with ``encode_group``'s output."""
    return [unit_mask(u, can_stim=can_stim, has_enemies=has_enemies) for u in units]
