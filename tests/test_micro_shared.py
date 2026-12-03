"""Tests for the helpers that training and the ladder bot must agree on.

Three runs trained with the trainer hard-coding ``is_stimmed=False`` in the
action mask and passing unit counts where the bot passes supply. Both were
re-implementations of something the other side also computed, so they drifted.
The fix is one shared function per quantity; these tests pin what each means.
"""

from __future__ import annotations

from bot.common.unit_types import FakeUnit, Vec2
from bot.micro.actions import ACTION_DIM, MicroAction, group_masks, legal_mask, unit_mask
from bot.micro.encoder import army_supply, health_fraction, is_stimmed


def unit(type_name: str = "MARINE", *, hp: float = 45.0, hp_max: float = 45.0, stim: bool = False):
    return FakeUnit(
        tag=1, position=Vec2(0.0, 0.0), health=hp, health_max=hp_max,
        _type_name=type_name, has_buff_stim=stim,
    )


# --------------------------------------------------------------------------
# action mask
# --------------------------------------------------------------------------


def test_a_healthy_marine_with_the_upgrade_may_stim():
    assert unit_mask(unit(), can_stim=True)[MicroAction.STIM]


def test_stim_is_masked_without_the_upgrade():
    assert not unit_mask(unit(), can_stim=False)[MicroAction.STIM]


def test_a_unit_already_under_stim_may_not_stim_again():
    """The bug: the trainer always said 'not stimmed', so the policy learned to
    spam an action the ladder bot masks out after the first use."""
    assert not unit_mask(unit(stim=True), can_stim=True)[MicroAction.STIM]


def test_stim_is_masked_at_low_health():
    assert not unit_mask(unit(hp=10.0), can_stim=True)[MicroAction.STIM]


def test_units_without_the_ability_are_never_offered_stim():
    for name in ("MEDIVAC", "SIEGETANK", "HELLION"):
        assert not unit_mask(unit(name), can_stim=True)[MicroAction.STIM]
    assert unit_mask(unit("MARAUDER", hp=125.0, hp_max=125.0), can_stim=True)[MicroAction.STIM]


def test_unit_mask_is_legal_mask_fed_from_the_unit():
    u = unit(hp=30.0, stim=True)
    assert unit_mask(u, can_stim=True, has_enemies=False) == legal_mask(
        has_enemies=False, can_stim=True, is_stimmed=True, hp_fraction=health_fraction(u)
    )


def test_group_masks_is_one_row_per_unit_in_order():
    squad = [unit(), unit(stim=True), unit("MEDIVAC")]
    masks = group_masks(squad, can_stim=True)
    assert len(masks) == 3 and all(len(row) == ACTION_DIM for row in masks)
    assert [row[MicroAction.STIM] for row in masks] == [True, False, False]
    assert group_masks([], can_stim=True) == []


def test_the_mask_and_the_observation_agree_on_who_is_stimmed():
    assert is_stimmed(unit(stim=True)) and not is_stimmed(unit())


# --------------------------------------------------------------------------
# supply
# --------------------------------------------------------------------------


def test_a_marauder_is_two_supply_not_one_unit():
    """The trainer passed len(units); the bot passes supply."""
    squad = [unit("MARINE")] * 8 + [unit("MARAUDER")] * 2
    assert army_supply(squad) == 12.0


def test_zerglings_are_half_a_supply():
    assert army_supply([unit("ZERGLING")] * 6) == 3.0


def test_unknown_types_count_one_and_nothing_counts_zero():
    assert army_supply([unit("SOMETHING_NEW")]) == 1.0
    assert army_supply([]) == 0.0


def test_type_names_are_matched_case_insensitively():
    assert army_supply([unit("Marauder")]) == 2.0
