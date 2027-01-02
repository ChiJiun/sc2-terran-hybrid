"""Tests for the discrete micro action space."""

from __future__ import annotations

import math

import pytest

from bot.common.unit_types import Vec2
from bot.micro.actions import (
    ACTION_DIM,
    MOVE_ACTIONS,
    MOVE_STEP,
    MicroAction,
    direction_of,
    is_move,
    legal_mask,
    move_target,
)


def test_action_dim_is_15_and_the_first_14_kept_their_numbers():
    assert ACTION_DIM == 15
    assert MicroAction.HOLD == 12 and MicroAction.ATTACK_BEST == 13 and MicroAction.NO_OP == 14


def test_move_actions_are_the_first_eight_and_contiguous():
    assert MOVE_ACTIONS == tuple(range(8))
    assert all(is_move(a) for a in MOVE_ACTIONS)
    assert not is_move(MicroAction.ATTACK_NEAREST)
    assert not is_move(MicroAction.HOLD)


def test_every_direction_is_a_unit_vector():
    """Diagonals must not be longer than cardinals.

    Building directions from (+-1, +-1) would make diagonal steps ~41% longer,
    which biases the policy toward diagonal movement for no strategic reason.
    """
    for a in MOVE_ACTIONS:
        assert direction_of(a).length == pytest.approx(1.0)


def test_directions_are_distinct_and_evenly_spaced():
    dirs = [direction_of(a) for a in MOVE_ACTIONS]
    angles = sorted(math.atan2(d.y, d.x) % (2 * math.pi) for d in dirs)
    gaps = [(angles[(i + 1) % 8] - angles[i]) % (2 * math.pi) for i in range(8)]
    for g in gaps:
        assert g == pytest.approx(math.pi / 4)


def test_compass_directions_point_where_their_names_say():
    assert direction_of(MicroAction.MOVE_N) == Vec2(0.0, 1.0)
    assert direction_of(MicroAction.MOVE_E) == Vec2(1.0, 0.0)
    assert direction_of(MicroAction.MOVE_S) == Vec2(0.0, -1.0)
    assert direction_of(MicroAction.MOVE_W) == Vec2(-1.0, 0.0)


def test_direction_of_rejects_non_move_actions():
    with pytest.raises(ValueError, match="STIM"):
        direction_of(MicroAction.STIM)


def test_move_target_steps_one_move_step_from_origin():
    origin = Vec2(10.0, 20.0)
    dest = move_target(origin, MicroAction.MOVE_N)
    assert dest.x == pytest.approx(10.0)
    assert dest.y == pytest.approx(20.0 + MOVE_STEP)
    assert (dest - origin).length == pytest.approx(MOVE_STEP)


def test_move_target_honours_custom_step():
    dest = move_target(Vec2(0.0, 0.0), MicroAction.MOVE_E, step=7.0)
    assert dest.x == pytest.approx(7.0)


# --------------------------------------------------------------------------
# legality mask
# --------------------------------------------------------------------------


def test_mask_has_one_entry_per_action():
    assert len(legal_mask(has_enemies=True, can_stim=True, is_stimmed=False)) == ACTION_DIM


def test_attacks_are_illegal_with_no_visible_enemy():
    mask = legal_mask(has_enemies=False, can_stim=False, is_stimmed=False)
    assert not mask[MicroAction.ATTACK_NEAREST]
    assert not mask[MicroAction.ATTACK_WEAKEST]
    assert not mask[MicroAction.ATTACK_BEST]


def test_attacks_are_legal_once_an_enemy_is_visible():
    mask = legal_mask(has_enemies=True, can_stim=False, is_stimmed=False)
    assert mask[MicroAction.ATTACK_NEAREST]
    assert mask[MicroAction.ATTACK_WEAKEST]


def test_stim_requires_tech_and_absence_of_existing_buff():
    assert legal_mask(has_enemies=True, can_stim=True, is_stimmed=False)[MicroAction.STIM]
    assert not legal_mask(has_enemies=True, can_stim=False, is_stimmed=False)[MicroAction.STIM]
    assert not legal_mask(has_enemies=True, can_stim=True, is_stimmed=True)[MicroAction.STIM]


def test_stim_is_illegal_at_low_health():
    """Stim costs 10 HP; a nearly dead Marine must not be able to kill itself."""
    mask = legal_mask(has_enemies=True, can_stim=True, is_stimmed=False, hp_fraction=0.1)
    assert not mask[MicroAction.STIM]


def test_movement_and_hold_are_always_legal_so_the_mask_is_never_empty():
    """An all-False mask would produce NaNs after the softmax."""
    for enemies in (True, False):
        for stim in (True, False):
            for stimmed in (True, False):
                for hp in (0.01, 1.0):
                    mask = legal_mask(
                        has_enemies=enemies,
                        can_stim=stim,
                        is_stimmed=stimmed,
                        hp_fraction=hp,
                    )
                    assert any(mask)
                    assert mask[MicroAction.HOLD]
                    assert mask[MicroAction.RETREAT]
                    assert all(mask[a] for a in MOVE_ACTIONS)
