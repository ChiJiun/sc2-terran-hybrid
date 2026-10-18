"""Tests for the unit interface boundary.

This file exists because of a specific failure. The encoder was written against a
``UnitView`` protocol that I invented from the documentation, and tested against
``FakeUnit``, which I also wrote. Both agreed on an attribute called
``type_name``. The real ``sc2.unit.Unit`` calls it ``name``, so 296 tests passed
and the first real game died immediately.

The lesson is that a hand-written fake proves nothing about the real interface
unless something compares the two. ``test_fake_unit_matches_the_real_unit``
below is that comparison; it skips when StarCraft II is unavailable, so it is
inert on the dev machine and load-bearing in the training environment.
"""

from __future__ import annotations

import pytest

from bot.common.unit_types import (
    FakeUnit,
    UnitBucket,
    Vec2,
    classify,
    unit_type_name,
)


# --------------------------------------------------------------------------
# the accessor
# --------------------------------------------------------------------------


def test_reads_type_name_when_present():
    """The spelling used by FakeUnit and the offline tests."""
    assert unit_type_name(FakeUnit(tag=1, position=Vec2(0, 0), _type_name="MARINE")) == "MARINE"


def test_reads_name_when_that_is_the_only_spelling():
    """This is what python-sc2's Unit actually provides."""

    class RealUnitShape:
        name = "Marauder"

    assert unit_type_name(RealUnitShape()) == "Marauder"


def test_falls_back_to_the_type_id_enum():
    class TypeId:
        name = "SIEGETANK"

    class OnlyTypeId:
        type_id = TypeId()

    assert unit_type_name(OnlyTypeId()) == "SIEGETANK"


def test_prefers_type_name_over_name_over_type_id():
    class TypeId:
        name = "FROM_TYPE_ID"

    class All:
        type_name = "FROM_TYPE_NAME"
        name = "FROM_NAME"
        type_id = TypeId()

    class NameAndId:
        name = "FROM_NAME"
        type_id = TypeId()

    assert unit_type_name(All()) == "FROM_TYPE_NAME"
    assert unit_type_name(NameAndId()) == "FROM_NAME"


def test_a_unit_with_no_type_information_degrades_to_empty_string():
    """Must not raise: the encoder runs on every unit every step, and an
    exception there ends the match."""

    class Nameless:
        pass

    assert unit_type_name(Nameless()) == ""
    assert classify(unit_type_name(Nameless())) is UnitBucket.WORKER_OTHER


def test_empty_or_non_string_names_are_ignored():
    class Blank:
        type_name = ""
        name = "Marine"

    class Weird:
        name = 12345
        type_id = None

    assert unit_type_name(Blank()) == "Marine", "empty string must not win"
    assert unit_type_name(Weird()) == "", "a non-string name must not be returned"


def test_the_accessor_works_on_the_units_the_encoder_actually_sees():
    from bot.micro.encoder import encode_unit

    class RealUnitShape:
        """python-sc2 spelling throughout: name, no type_name."""

        def __init__(self, tag, x, y, name="Marine"):
            self.tag = tag
            self.position = Vec2(x, y)
            self.name = name
            self.health = self.health_max = 45.0
            self.shield = self.shield_max = 0.0
            self.weapon_cooldown = 0.0
            self.is_flying = False

    me = RealUnitShape(1, 0.0, 0.0)
    ally = RealUnitShape(2, 1.0, 0.0)
    foe = RealUnitShape(50, 3.0, 0.0, name="Zergling")

    obs = encode_unit(me, [me, ally], [foe])
    # Marine and Zergling are both GROUND_LIGHT, so the one-hot must be set --
    # before the fix these slots were all zero because classify() raised.
    from bot.micro.encoder import ALLY_SLICE, ENEMY_SLICE

    ally_onehot = obs[ALLY_SLICE.start + 3 : ALLY_SLICE.start + 7]
    enemy_onehot = obs[ENEMY_SLICE.start + 3 : ENEMY_SLICE.start + 7]
    assert ally_onehot.tolist() == [1.0, 0.0, 0.0, 0.0]
    assert enemy_onehot.tolist() == [1.0, 0.0, 0.0, 0.0]


# --------------------------------------------------------------------------
# the guard that was missing
# --------------------------------------------------------------------------

# Attributes the encoder, the scripted micro and the dispatcher read off units.
# Kept explicit rather than derived, so adding a new one is a deliberate act that
# also has to be justified against the real Unit.
ATTRIBUTES_WE_READ = (
    "tag",
    "position",
    "health",
    "health_max",
    "shield",
    "shield_max",
    "weapon_cooldown",
    "is_flying",
    "buffs",
    "is_structure",
    "is_snapshot",
    "can_attack",
    "type_id",
)


@pytest.mark.requires_sc2
def test_fake_unit_matches_the_real_unit():
    """Every attribute we read must exist on the real ``Unit``.

    Skipped without StarCraft II, so this is inert locally and load-bearing in
    the training environment. It is the check whose absence let ``type_name``
    through.
    """
    Unit = pytest.importorskip("sc2.unit", reason="needs python-sc2").Unit

    members = set(dir(Unit))
    missing = [a for a in ATTRIBUTES_WE_READ if a not in members]
    assert not missing, (
        f"the code reads {missing} off units, but sc2.unit.Unit has no such "
        "attribute -- the offline fake has drifted from reality"
    )


@pytest.mark.requires_sc2
def test_type_name_is_still_absent_from_the_real_unit():
    """Documents *why* ``unit_type_name`` exists.

    If a future python-sc2 adds ``type_name``, this fails and the indirection can
    be simplified away. Until then it is load-bearing.
    """
    Unit = pytest.importorskip("sc2.unit", reason="needs python-sc2").Unit
    assert "type_name" not in set(dir(Unit)), (
        "python-sc2 now provides Unit.type_name; unit_type_name() can be simplified"
    )
    assert "name" in set(dir(Unit))
