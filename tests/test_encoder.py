"""Tests for the egocentric observation encoder.

These are the highest-value tests in the project. The encoder writes into a flat
112-element array by computed offset, so an off-by-one in one block silently
corrupts the next one; the model would still train, just on garbage. Every
block boundary is therefore asserted explicitly.
"""

from __future__ import annotations

import numpy as np
import pytest

from bot.common.unit_types import FakeUnit, UnitBucket, Vec2, centroid, classify
from bot.micro.encoder import (
    ALLY_DIMS,
    ALLY_SLICE,
    ENEMY_DIMS,
    ENEMY_SLICE,
    GLOBAL_SLICE,
    NUM_ALLY_SLOTS,
    NUM_ENEMY_SLOTS,
    OBS_DIM,
    TACTIC_SLICE,
    UNIT_SLICE,
    SELF_SLICE,
    VISION_RADIUS,
    encode_group,
    encode_unit,
    health_fraction,
    nearest,
)


def marine(tag: int, x: float, y: float, **kw) -> FakeUnit:
    return FakeUnit(tag=tag, position=Vec2(x, y), health=45.0, health_max=45.0, **kw)


def zergling(tag: int, x: float, y: float, **kw) -> FakeUnit:
    return FakeUnit(
        tag=tag, position=Vec2(x, y), health=35.0, health_max=35.0, _type_name="ZERGLING", **kw
    )


# --------------------------------------------------------------------------
# layout
# --------------------------------------------------------------------------


def test_obs_dim_is_122_with_the_original_83_and_112_in_front():
    assert OBS_DIM == 122
    assert GLOBAL_SLICE.stop == 83
    assert TACTIC_SLICE.stop == 112


def test_slices_tile_the_vector_without_gaps_or_overlap():
    """The six blocks must exactly partition [0, 122)."""
    assert SELF_SLICE.start == 0
    assert SELF_SLICE.stop == ALLY_SLICE.start
    assert ALLY_SLICE.stop == ENEMY_SLICE.start
    assert ENEMY_SLICE.stop == GLOBAL_SLICE.start
    assert GLOBAL_SLICE.stop == TACTIC_SLICE.start
    assert TACTIC_SLICE.stop == UNIT_SLICE.start
    assert UNIT_SLICE.stop == OBS_DIM
    assert ALLY_SLICE.stop - ALLY_SLICE.start == NUM_ALLY_SLOTS * ALLY_DIMS
    assert ENEMY_SLICE.stop - ENEMY_SLICE.start == NUM_ENEMY_SLOTS * ENEMY_DIMS


def test_encode_returns_float32_of_exact_shape():
    me = marine(1, 0, 0)
    obs = encode_unit(me, [me], [])
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32


# --------------------------------------------------------------------------
# self block
# --------------------------------------------------------------------------


def test_self_block_reports_damage():
    me = marine(1, 0, 0)
    me.health = 22.5
    obs = encode_unit(me, [me], [])
    assert obs[0] == pytest.approx(0.5)


def test_self_block_cooldown_is_normalised_and_clipped():
    me = marine(1, 0, 0, weapon_cooldown=1000.0)
    obs = encode_unit(me, [me], [])
    assert obs[1] == pytest.approx(1.0), "absurd cooldown must clip, not overflow"

    ready = marine(2, 0, 0, weapon_cooldown=0.0)
    assert encode_unit(ready, [ready], [])[1] == pytest.approx(0.0)


def test_self_block_detects_stim_via_flag_and_via_buffs():
    flagged = marine(1, 0, 0, has_buff_stim=True)
    assert encode_unit(flagged, [flagged], [])[2] == pytest.approx(1.0)

    class BuffId:
        """Stands in for ``sc2.ids.buff_id.BuffId.STIMPACK``."""

        name = "STIMPACK"

    class RealUnitShape:
        """Mimics ``sc2.unit.Unit``: exposes ``buffs``, has no ``has_buff_stim``."""

        tag = 2
        position = Vec2(0.0, 0.0)
        health = health_max = 45.0
        shield = shield_max = 0.0
        weapon_cooldown = 0.0
        is_flying = False
        type_name = "MARINE"
        buffs = (BuffId(),)

    viabuff = RealUnitShape()
    assert encode_unit(viabuff, [viabuff], [])[2] == pytest.approx(1.0)


def test_stim_detection_degrades_to_zero_when_neither_source_exists():
    """A python-sc2 API change must not crash the encoder mid-ladder-match."""

    class NoBuffInfo:
        tag = 3
        position = Vec2(0.0, 0.0)
        health = health_max = 45.0
        shield = shield_max = 0.0
        weapon_cooldown = 0.0
        is_flying = False
        type_name = "MARINE"

    lean = NoBuffInfo()
    assert encode_unit(lean, [lean], [])[2] == pytest.approx(0.0)


def test_self_block_offset_to_centroid_points_at_the_army():
    """A unit west of its army must see a positive x offset toward the centroid."""
    me = marine(1, 0.0, 0.0)
    army = [me, marine(2, 6.0, 0.0), marine(3, 6.0, 0.0)]
    obs = encode_unit(me, army, [])
    expected_x = (centroid(army).x - 0.0) / VISION_RADIUS
    assert obs[3] == pytest.approx(expected_x)
    assert obs[3] > 0.0
    assert obs[4] == pytest.approx(0.0)


# --------------------------------------------------------------------------
# neighbour blocks
# --------------------------------------------------------------------------


def test_observer_is_absent_from_its_own_ally_slots():
    me = marine(1, 0, 0)
    obs = encode_unit(me, [me], [])
    assert np.all(obs[ALLY_SLICE] == 0.0), "self must be excluded by tag"


def test_ally_slot_encodes_relative_position_and_type():
    me = marine(1, 0, 0)
    friend = marine(2, VISION_RADIUS / 2.0, 0.0)
    obs = encode_unit(me, [me, friend], [])
    o = ALLY_SLICE.start
    assert obs[o] == pytest.approx(0.5)
    assert obs[o + 1] == pytest.approx(0.0)
    assert obs[o + 2] == pytest.approx(1.0)
    onehot = obs[o + 3 : o + 3 + 4]
    assert onehot.tolist() == [1.0, 0.0, 0.0, 0.0], "Marine is GROUND_LIGHT"


def test_neighbours_are_ordered_nearest_first():
    me = marine(1, 0, 0)
    near, far = marine(2, 1.0, 0.0), marine(3, 5.0, 0.0)
    obs = encode_unit(me, [me, far, near], [])  # deliberately unsorted input
    o = ALLY_SLICE.start
    assert obs[o] == pytest.approx(1.0 / VISION_RADIUS)
    assert obs[o + ALLY_DIMS] == pytest.approx(5.0 / VISION_RADIUS)


def test_unused_neighbour_slots_are_all_zero():
    """Padding must be zero everywhere, including the one-hot.

    A present unit always carries exactly one 1.0 in its one-hot, so an
    all-zero slot is an unambiguous "empty" signal to the network.
    """
    me = marine(1, 0, 0)
    obs = encode_unit(me, [me, marine(2, 1, 0)], [zergling(9, 2, 0)])
    ally_tail = obs[ALLY_SLICE.start + ALLY_DIMS : ALLY_SLICE.stop]
    enemy_tail = obs[ENEMY_SLICE.start + ENEMY_DIMS : ENEMY_SLICE.stop]
    assert np.all(ally_tail == 0.0)
    assert np.all(enemy_tail == 0.0)


def test_neighbour_slots_saturate_and_do_not_overflow_into_next_block():
    """More neighbours than slots must not corrupt the following block."""
    me = marine(1, 0, 0)
    allies = [me] + [marine(t, t * 0.5, 0.0) for t in range(2, 20)]
    enemies = [zergling(t, -t * 0.5, 0.0) for t in range(100, 120)]
    obs = encode_unit(me, allies, enemies, own_supply=10.0, enemy_supply=10.0)
    assert obs.shape == (OBS_DIM,)
    # global block must still hold exactly what we passed in
    assert obs[GLOBAL_SLICE.start] == pytest.approx(0.5)
    assert obs[GLOBAL_SLICE.start + 1] == pytest.approx(0.5)


def test_positions_beyond_vision_are_clipped_to_unit_range():
    me = marine(1, 0, 0)
    obs = encode_unit(me, [me, marine(2, 500.0, -500.0)], [])
    o = ALLY_SLICE.start
    assert obs[o] == pytest.approx(1.0)
    assert obs[o + 1] == pytest.approx(-1.0)


def test_enemy_slot_flags_the_unit_it_is_aiming_at():
    me = marine(1, 0, 0)
    shooter, bystander = zergling(50, 1.0, 0.0), zergling(51, 2.0, 0.0)
    obs = encode_unit(
        me, [me], [shooter, bystander], enemy_targets={50: 1, 51: 999}
    )
    o = ENEMY_SLICE.start
    assert obs[o + 3 + 4] == pytest.approx(1.0), "nearest enemy targets me"
    assert obs[o + ENEMY_DIMS + 3 + 4] == pytest.approx(0.0), "second enemy targets someone else"


def test_flying_units_classify_as_air_even_with_unknown_type_name():
    me = marine(1, 0, 0)
    ufo = FakeUnit(tag=7, position=Vec2(1, 0), is_flying=True, _type_name="PATCH_2027_FLYER")
    obs = encode_unit(me, [me], [ufo])
    o = ENEMY_SLICE.start
    assert obs[o + 3 : o + 7].tolist() == [0.0, 0.0, 1.0, 0.0]


# --------------------------------------------------------------------------
# global block
# --------------------------------------------------------------------------


def test_supply_ratio_reflects_relative_strength_and_sums_to_one():
    me = marine(1, 0, 0)
    obs = encode_unit(me, [me], [], own_supply=30.0, enemy_supply=10.0)
    own, foe = obs[GLOBAL_SLICE.start], obs[GLOBAL_SLICE.start + 1]
    assert own == pytest.approx(0.75)
    assert own + foe == pytest.approx(1.0)


def test_zero_supply_yields_neutral_ratio_not_nan():
    me = marine(1, 0, 0)
    obs = encode_unit(me, [me], [], own_supply=0.0, enemy_supply=0.0)
    assert obs[GLOBAL_SLICE.start] == pytest.approx(0.5)
    assert not np.isnan(obs).any()


def test_engagement_time_is_normalised_and_clipped():
    me = marine(1, 0, 0)
    assert encode_unit(me, [me], [], engagement_seconds=30.0)[GLOBAL_SLICE.start + 2] == pytest.approx(0.5)
    assert encode_unit(me, [me], [], engagement_seconds=9999.0)[GLOBAL_SLICE.start + 2] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# invariants that protect training
# --------------------------------------------------------------------------


def test_all_features_stay_within_minus_one_to_one():
    """The network has no input normalisation layer, so the encoder owns this."""
    me = marine(1, 0, 0, weapon_cooldown=999.0)
    allies = [me] + [marine(t, t * 7.0, -t * 7.0) for t in range(2, 12)]
    enemies = [zergling(t, -t * 9.0, t * 9.0, weapon_cooldown=99.0) for t in range(50, 60)]
    obs = encode_unit(
        me, allies, enemies, own_supply=200.0, enemy_supply=1.0, engagement_seconds=1e6
    )
    assert obs.min() >= -1.0
    assert obs.max() <= 1.0
    assert np.isfinite(obs).all()


def test_encoding_is_deterministic_across_input_permutations():
    """Same world, shuffled lists -> identical vector.

    Without the tag tie-break in ``nearest`` this fails for equidistant units,
    and training becomes irreproducible in a way that is very hard to notice.
    """
    me = marine(1, 0, 0)
    allies = [me, marine(2, 3.0, 0.0), marine(3, 0.0, 3.0), marine(4, -3.0, 0.0)]
    enemies = [zergling(50, 0.0, -3.0), zergling(51, 3.0, 3.0)]
    ref = encode_unit(me, allies, enemies)
    for _ in range(20):
        a = allies[:]
        e = enemies[:]
        np.random.shuffle(a)
        np.random.shuffle(e)
        np.testing.assert_array_equal(encode_unit(me, a, e), ref)


def test_health_fraction_includes_shields_for_protoss():
    stalker = FakeUnit(
        tag=1, position=Vec2(0, 0), health=80.0, health_max=80.0,
        shield=0.0, shield_max=80.0, _type_name="STALKER",
    )
    assert health_fraction(stalker) == pytest.approx(0.5), "depleted shield is half of total"


def test_health_fraction_of_zero_max_unit_is_zero_not_nan():
    ghostly = FakeUnit(tag=1, position=Vec2(0, 0), health=0.0, health_max=0.0)
    assert health_fraction(ghostly) == 0.0


# --------------------------------------------------------------------------
# helpers and batching
# --------------------------------------------------------------------------


def test_nearest_breaks_ties_by_tag():
    origin = Vec2(0, 0)
    same_spot = [marine(9, 1.0, 0.0), marine(3, 1.0, 0.0), marine(7, 1.0, 0.0)]
    assert [u.tag for u in nearest(origin, same_spot, 3)] == [3, 7, 9]


def test_nearest_excludes_by_tag():
    origin = Vec2(0, 0)
    pool = [marine(1, 0.0, 0.0), marine(2, 1.0, 0.0)]
    assert [u.tag for u in nearest(origin, pool, 5, exclude_tag=1)] == [2]


def test_encode_group_stacks_one_row_per_unit():
    army = [marine(t, float(t), 0.0) for t in range(1, 5)]
    batch = encode_group(army, army, [zergling(50, 0.0, 5.0)])
    assert batch.shape == (4, OBS_DIM)
    assert batch.dtype == np.float32


def test_encode_group_of_no_units_is_empty_but_correctly_shaped():
    """Lets callers feed a wiped-out army into a batched policy unguarded."""
    batch = encode_group([], [], [])
    assert batch.shape == (0, OBS_DIM)


def test_classify_maps_representatives_of_each_bucket():
    assert classify("MARINE") is UnitBucket.GROUND_LIGHT
    assert classify("MARAUDER") is UnitBucket.GROUND_ARMORED
    assert classify("MUTALISK") is UnitBucket.AIR
    assert classify("SCV") is UnitBucket.WORKER_OTHER
    assert classify("") is UnitBucket.WORKER_OTHER
    assert classify("SCV", is_flying=True) is UnitBucket.WORKER_OTHER, "workers win over flying"
