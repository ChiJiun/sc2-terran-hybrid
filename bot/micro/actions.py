"""Discrete micro action space shared by training and the ladder bot.

Thirteen actions: eight compass moves, two targeting choices, Stimpack,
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


ACTION_DIM = len(MicroAction)
assert ACTION_DIM == 13, f"action layout drifted: {ACTION_DIM} != 13"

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
    mask[MicroAction.STIM] = bool(can_stim) and not bool(is_stimmed) and hp_fraction > 0.25
    return mask
