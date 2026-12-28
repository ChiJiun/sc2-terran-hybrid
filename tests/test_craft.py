"""Each kind of unit fights in its own way."""

from types import SimpleNamespace

import pytest

from bot.micro.craft import CRAFT, PROVEN, order

anywhere = lambda x, y: True


def unit(name, x, y=0.0, *, cooldown=0.0, health=100.0, flying=False, tag=1, air_range=0.0, target=None):
    return SimpleNamespace(
        name=name, type_id=SimpleNamespace(name=name), position=(x, y), radius=0.5, health=health, shield=0.0,
        weapon_cooldown=cooldown, is_flying=flying, tag=tag, air_range=air_range, order_target=target,
    )


def test_hellions_shoot_light_units_first():
    roach, ling = unit("ROACH", 4, tag=2), unit("ZERGLING", 4, 1, health=35, tag=3)
    assert order(unit("HELLION", 0), [roach, ling], anywhere).target is ling
    assert order(unit("SIEGETANK", 0), [roach, ling], anywhere).target is roach


def test_a_hellion_backs_off_while_it_reloads_and_a_hellbat_does_not():
    ling = unit("ZERGLING", 2, tag=2)
    x, y = order(unit("HELLION", 0, cooldown=20), [ling], anywhere).spot
    assert x < 0 and abs(y) < 1e-6
    assert order(unit("HELLIONTANK", 0, cooldown=20), [ling], anywhere).target is ling


def test_a_target_is_kept_while_it_is_in_reach():
    roach, ling = unit("ROACH", 4, tag=2), unit("ZERGLING", 4, 1, health=35, tag=3)
    assert order(unit("THOR", 0, target=9), [roach, ling], anywhere).target is roach
    assert order(unit("THOR", 0, target=3), [roach, ling], anywhere).target is ling


def test_hellions_shoot_where_most_stand_in_a_line():
    alone = unit("ZERGLING", 0, 4, health=35, tag=2)
    row = [unit("ZERGLING", x, health=35, tag=3 + x) for x in (2, 3, 4)]
    assert order(unit("HELLION", 0), [alone, *row], anywhere).target in row


def test_nobody_runs_from_what_outranges_it():
    colossus = unit("COLOSSUS", 4, tag=2)
    assert order(unit("HELLION", 0, cooldown=20), [colossus], anywhere).spot is None


def test_backing_off_goes_round_a_wall():
    ling = unit("ZERGLING", 2, tag=2)
    x, y = order(unit("HELLION", 0, cooldown=20), [ling], lambda x, y: abs(y) > 0.5).spot
    assert abs(y) > 0.5


def test_backing_off_stays_near_enough_for_the_next_shot():
    ling = unit("ZERGLING", 2.5, tag=2)
    spot = order(unit("HELLION", 0, cooldown=20), [ling], anywhere).spot
    after = unit("HELLION", *spot)
    assert order(after, [ling], anywhere).target is ling


def test_vikings_shoot_flyers_only_and_what_they_are_asked_to():
    marine, viking = unit("MARINE", 3, tag=2, air_range=5.0), unit("VIKINGFIGHTER", 0, flying=True)
    ship, other = unit("CARRIER", 9, tag=3, flying=True), unit("MUTALISK", 3, tag=4, flying=True, air_range=3.0)
    assert order(viking, [marine], anywhere).target is None
    assert order(viking, [marine, ship, other], anywhere, prey=[ship]).target is ship


def test_a_viking_keeps_away_from_marines_below_while_it_reloads():
    marine, viking = unit("MARINE", 3, tag=2, air_range=5.0), unit("VIKINGFIGHTER", 0, flying=True, cooldown=20)
    assert order(viking, [marine], lambda x, y: False).spot[0] < 0


def test_only_known_kinds_fight_in_their_own_way():
    assert PROVEN <= set(CRAFT) and "THOR" not in PROVEN


@pytest.mark.parametrize("name", CRAFT)
def test_far_away_there_is_nothing_to_do(name):
    order_ = order(unit(name, 0), [unit("ZERGLING", 40, tag=2)], anywhere)
    assert order_.target is None and order_.spot is None
