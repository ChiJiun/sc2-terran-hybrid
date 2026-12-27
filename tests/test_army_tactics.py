"""Tests for army-level movement decisions (``bot/tactics/army.py``).

These are the rules that decide whether an army arrives together, and they
only ever misbehave ten minutes into a game -- which is exactly why they are
pure and tested here instead.
"""

from __future__ import annotations

import numpy as np
import pytest

from bot.tactics.army import (
    ENEMY_RADIUS,
    FIGHT_RADIUS,
    Guns,
    Hunt,
    Lookout,
    Sweep,
    Regroup,
    Role,
    Squads,
    as_xy,
    centre_and_spread,
    engaged_masks,
    unopposed,
)

# --------------------------------------------------------------------------
# who is in the fight
# --------------------------------------------------------------------------


def test_units_near_an_enemy_fight_and_distant_ones_march():
    own = as_xy([(10, 10), (12, 10), (80, 80)])
    enemy = as_xy([(15, 10)])
    own_mask, enemy_mask = engaged_masks(own, enemy)
    assert own_mask.tolist() == [True, True, False]
    assert enemy_mask.tolist() == [True]


def test_enemies_far_from_every_fighting_unit_are_left_out():
    """Micro's five neighbour slots should not be spent on another fight."""
    own = as_xy([(10, 10), (80, 80)])
    enemy = as_xy([(14, 10), (80 + FIGHT_RADIUS + 5, 80)])
    own_mask, enemy_mask = engaged_masks(own, enemy)
    assert own_mask.tolist() == [True, False]
    assert enemy_mask.tolist() == [True, False]


def test_the_enemy_radius_is_wider_than_the_fight_radius():
    assert ENEMY_RADIUS > FIGHT_RADIUS
    own = as_xy([(0, 0), (FIGHT_RADIUS - 1, 0)])
    enemy = as_xy([(-(FIGHT_RADIUS - 1), 0), (2 * FIGHT_RADIUS, 0)])
    own_mask, enemy_mask = engaged_masks(own, enemy)
    assert own_mask.tolist() == [True, False] or own_mask.tolist() == [True, True]
    assert enemy_mask[0]


def test_no_enemies_or_no_army_means_no_fight():
    own_mask, enemy_mask = engaged_masks(as_xy([(1, 1)]), as_xy([]))
    assert own_mask.tolist() == [False] and enemy_mask.tolist() == []
    own_mask, enemy_mask = engaged_masks(as_xy([]), as_xy([(1, 1)]))
    assert own_mask.tolist() == [] and enemy_mask.tolist() == [False]


# --------------------------------------------------------------------------
# gathering
# --------------------------------------------------------------------------


def test_spread_ignores_a_single_straggler():
    tight = [(50 + i % 4, 50 + i // 4) for i in range(16)]
    (_, _), spread = centre_and_spread(as_xy(tight + [(5, 5)]))
    assert spread < 5.0


def test_spread_of_an_empty_group_is_zero():
    assert centre_and_spread(as_xy([])) == ((0.0, 0.0), 0.0)


def test_regroup_has_hysteresis():
    r = Regroup(start=13.0, stop=7.0, max_seconds=60.0)
    assert r.update(10.0, now=0.0) is False, "not strung out enough to stop for"
    assert r.update(14.0, now=1.0) is True
    assert r.update(10.0, now=2.0) is True, "keep gathering until properly tight"
    assert r.update(6.0, now=3.0) is False
    assert r.update(10.0, now=4.0) is False


def test_regroup_gives_up_on_a_stuck_unit():
    """A Marine trapped behind a building must not freeze the army for good."""
    r = Regroup(start=13.0, stop=7.0, max_seconds=12.0)
    assert r.update(20.0, now=100.0) is True
    assert r.update(20.0, now=111.0) is True
    assert r.update(20.0, now=112.5) is False


def test_regroup_marches_for_a_while_after_giving_up():
    """Without a rest the army would stop again on the very next step and never
    cross the map."""
    r = Regroup(start=13.0, stop=7.0, max_seconds=12.0)
    assert r.update(20.0, now=100.0) is True
    assert r.update(20.0, now=112.5) is False
    assert r.update(20.0, now=113.0) is False
    assert r.update(20.0, now=124.0) is False
    assert r.update(20.0, now=125.0) is True


# --------------------------------------------------------------------------
# reinforcements
# --------------------------------------------------------------------------

FRONT = [(100.0 + i, 100.0) for i in range(10)]
HOME = (20.0, 20.0)


def test_everyone_is_main_when_not_attacking():
    s = Squads()
    roles, centre = s.update(list(range(3)), as_xy([(1, 1), (2, 2), (90, 90)]), attacking=False)
    assert roles == [Role.MAIN] * 3
    assert centre is not None


def test_an_attack_starts_with_the_whole_army_as_the_main_body():
    s = Squads()
    roles, _ = s.update(list(range(10)), as_xy(FRONT), attacking=True)
    assert roles == [Role.MAIN] * 10


def test_a_new_unit_waits_at_home_instead_of_walking_alone():
    """The baseline's reinforcements crossed the map one at a time."""
    s = Squads(batch=6)
    s.update(list(range(10)), as_xy(FRONT), attacking=True)
    roles, centre = s.update(list(range(11)), as_xy(FRONT + [HOME]), attacking=True)
    assert roles[:10] == [Role.MAIN] * 10
    assert roles[10] is Role.HOLD
    assert centre is not None and centre[0] > 90, "centre is the main body's, not everyone's"


def test_reinforcements_leave_together_once_a_batch_has_gathered():
    s = Squads(batch=6)
    s.update(list(range(10)), as_xy(FRONT), attacking=True)
    roles, _ = s.update(list(range(16)), as_xy(FRONT + [HOME] * 6), attacking=True)
    assert roles[10:] == [Role.CONVOY] * 6


def test_a_convoy_keeps_going_after_losing_a_member():
    """Dropping below the batch size mid-journey must not turn it round."""
    s = Squads(batch=6)
    s.update(list(range(10)), as_xy(FRONT), attacking=True)
    s.update(list(range(16)), as_xy(FRONT + [HOME] * 6), attacking=True)
    mid = [(60.0, 60.0)] * 4
    roles, _ = s.update(list(range(14)), as_xy(FRONT + mid), attacking=True)
    assert roles[10:] == [Role.CONVOY] * 4


def test_a_convoy_merges_into_the_main_body_on_arrival():
    s = Squads(batch=6, join_radius=12.0)
    s.update(list(range(10)), as_xy(FRONT), attacking=True)
    s.update(list(range(16)), as_xy(FRONT + [HOME] * 6), attacking=True)
    arrived = [(103.0, 104.0)] * 6
    roles, _ = s.update(list(range(16)), as_xy(FRONT + arrived), attacking=True)
    assert roles == [Role.MAIN] * 16
    # ...and the next single unit waits again.
    roles, _ = s.update(list(range(17)), as_xy(FRONT + arrived + [HOME]), attacking=True)
    assert roles[16] is Role.HOLD


def test_when_the_main_body_dies_the_survivors_become_it():
    s = Squads(batch=6)
    s.update(list(range(10)), as_xy(FRONT), attacking=True)
    roles, _ = s.update([20, 21], as_xy([HOME, HOME]), attacking=True)
    assert roles == [Role.MAIN, Role.MAIN]


def test_squads_forget_everything_when_the_attack_ends():
    s = Squads()
    s.update(list(range(10)), as_xy(FRONT), attacking=True)
    s.update(list(range(10)), as_xy(FRONT), attacking=False)
    assert not s.main and not s.convoy_moving


def test_an_empty_army_is_handled():
    s = Squads()
    assert s.update([], as_xy([]), attacking=True) == ([], None)


# --------------------------------------------------------------------------
# where to attack
# --------------------------------------------------------------------------

ENEMY_START = (150.0, 150.0)
EXPANSIONS = [(150.0, 150.0), (140.0, 130.0), (100.0, 100.0), (30.0, 30.0)]


def test_attacks_the_nearest_known_building():
    h = Hunt()
    target = h.target((100.0, 100.0), [(150.0, 150.0), (110.0, 105.0)], ENEMY_START, EXPANSIONS)
    assert target == (110.0, 105.0)


def test_goes_to_the_enemy_start_when_nothing_is_known():
    assert Hunt().target((20.0, 20.0), [], ENEMY_START, EXPANSIONS) == ENEMY_START


def test_tours_the_expansions_after_the_start_is_empty():
    """The baseline stood on the razed main until the game was called a draw."""
    h = Hunt(arrive_radius=7.0)
    assert h.target((148.0, 148.0), [], ENEMY_START, EXPANSIONS) == (140.0, 130.0)
    assert h.target((140.0, 131.0), [], ENEMY_START, EXPANSIONS) == (100.0, 100.0)
    assert h.target((100.0, 100.0), [], ENEMY_START, EXPANSIONS) == (30.0, 30.0)
    # ...and round again rather than stopping.
    assert h.target((30.0, 30.0), [], ENEMY_START, EXPANSIONS) == ENEMY_START


def test_the_search_goes_on_where_it_was_after_razing_a_building_on_the_way():
    """It used to start over at the enemy main, razed long ago, every time."""
    h = Hunt()
    h.target((148.0, 148.0), [], ENEMY_START, EXPANSIONS, now=10.0)
    assert h.target((145.0, 140.0), [(60.0, 60.0)], ENEMY_START, EXPANSIONS, now=11.0) == (60.0, 60.0)
    assert h.target((60.0, 60.0), [], ENEMY_START, EXPANSIONS, now=40.0) == (30.0, 30.0)


def test_a_place_anyone_has_looked_at_needs_no_visit():
    lookout = Lookout(recent=150.0)
    h = Hunt(lookout=lookout)
    lookout.update([ENEMY_START, (140.0, 130.0)], lambda x, y: True, 100.0)
    assert h.target((120.0, 120.0), [], ENEMY_START, EXPANSIONS, now=101.0) == (100.0, 100.0)
    # Something else sees it while the army is still on its way.
    lookout.update([(100.0, 100.0)], lambda x, y: True, 105.0)
    assert h.target((115.0, 115.0), [], ENEMY_START, EXPANSIONS, now=105.0) == (30.0, 30.0)
    # Long enough ago, it may have been built on again.
    lookout.update([(100.0, 100.0), (30.0, 30.0)], lambda x, y: True, 300.0)
    assert h.target((120.0, 120.0), [], ENEMY_START, EXPANSIONS, now=301.0) == (140.0, 130.0)


def test_an_army_with_only_buildings_left_to_shoot_does_not_stop_to_gather():
    assert unopposed(95.0, 3.0, broke_in=True)
    assert not unopposed(95.0, 20.0, broke_in=True), "there is an army out there"
    assert not unopposed(30.0, 0.0, broke_in=True), "a small army stays together"
    assert not unopposed(62.0, 3.0, broke_in=False), "their army has just not been met yet"


def test_a_building_behind_siege_tanks_is_left_for_later():
    near, far = (20.0, 0.0), (0.0, 45.0)
    guns = [(22.0, 3.0), (24.0, 0.0)]
    hunt = Hunt()
    assert hunt.target((0.0, 0.0), [near, far], ENEMY_START, EXPANSIONS) == near
    assert hunt.target((0.0, 0.0), [near, far], ENEMY_START, EXPANSIONS, guns=guns) == far
    # It is still attacked when nothing else is in reach.
    assert hunt.target((0.0, 0.0), [near], ENEMY_START, EXPANSIONS, guns=guns) == near
    assert hunt.target((0.0, 0.0), [near, (0.0, 95.0)], ENEMY_START, EXPANSIONS, guns=guns) == near


def test_dug_in_tanks_are_remembered_until_they_are_known_to_be_gone():
    dark, lit = (lambda x, y: False), (lambda x, y: True)
    guns = Guns()
    guns.update([(1, 5.0, 5.0), (2, 9.0, 9.0)], [], lit, 10.0)
    guns.update([], [], dark, 20.0)
    assert guns.spots == [(5.0, 5.0), (9.0, 9.0)]
    guns.update([], [2], dark, 21.0)  # seen driving elsewhere
    assert guns.spots == [(5.0, 5.0)]
    guns.update([], [], lit, 22.0)  # we look, and it is not there
    assert guns.spots == []
    guns.update([(3, 1.0, 1.0)], [], lit, 30.0)
    guns.update([], [], dark, 200.0)
    assert guns.spots == []


def test_hunt_is_deterministic_on_ties():
    a = Hunt().target((0.0, 0.0), [(5.0, 0.0), (0.0, 5.0)], ENEMY_START, EXPANSIONS)
    b = Hunt().target((0.0, 0.0), [(0.0, 5.0), (5.0, 0.0)], ENEMY_START, EXPANSIONS)
    assert a == b


def test_masks_are_numpy_bool_arrays():
    own_mask, enemy_mask = engaged_masks(as_xy([(0, 0)]), as_xy([(1, 1)]))
    assert own_mask.dtype == np.bool_ and enemy_mask.dtype == np.bool_


# --------------------------------------------------------------------------
# support_point
# --------------------------------------------------------------------------


def test_healers_go_home_when_there_is_no_army():
    from bot.tactics.army import support_point

    assert support_point(as_xy([]), np.zeros(0, dtype=bool), (10.0, 20.0)) == (10.0, 20.0)


def test_healers_stand_just_behind_the_fight():
    from bot.tactics.army import support_point

    xy = as_xy([(50, 50), (52, 50), (10, 10)])
    fighting = np.array([True, True, False])
    x, y = support_point(xy, fighting, (11.0, 50.0), standoff=3.0)
    # centre of the two fighters is (51, 50); home is straight to the west
    assert (round(x, 3), round(y, 3)) == (48.0, 50.0)


def test_healers_follow_the_bulk_of_a_split_army_not_the_empty_middle():
    """Mean of four at home and five at the enemy base is nobody's position."""
    from bot.tactics.army import support_point

    xy = as_xy([(10, 10)] * 4 + [(100, 100)] * 5)
    assert support_point(xy, np.zeros(9, dtype=bool), (10.0, 10.0)) == (100.0, 100.0)


def test_healers_do_not_overshoot_home_when_the_fight_is_on_top_of_it():
    from bot.tactics.army import support_point

    xy = as_xy([(11, 10), (12, 10)])
    x, y = support_point(xy, np.array([True, True]), (10.0, 10.0), standoff=3.0)
    assert (x, y) == (11.5, 10.0)


def test_an_army_that_cannot_reach_a_stop_goes_on_to_the_next():
    """Forty units do not fit around one point: their middle stayed 9 away and
    a won game was called a draw."""
    h = Hunt(patience=10.0)
    stuck = (150.0, 141.0)
    seen = [h.target(stuck, [], ENEMY_START, EXPANSIONS, now=float(t)) for t in range(13)]
    assert seen[0] == ENEMY_START
    assert seen[9] == ENEMY_START
    assert seen[-1] == (140.0, 130.0)


def test_a_slow_army_is_not_a_stuck_one():
    h = Hunt(patience=10.0)
    for t in range(60):
        assert h.target((20.0 + 1.5 * t, 150.0), [], ENEMY_START, EXPANSIONS, now=float(t)) == ENEMY_START


def test_a_fight_on_the_way_does_not_count_as_being_stuck():
    h = Hunt(patience=10.0)
    h.target((100.0, 100.0), [], ENEMY_START, EXPANSIONS, now=0.0)
    assert h.target((100.0, 100.0), [], ENEMY_START, EXPANSIONS, now=60.0) == ENEMY_START


def test_the_sweep_sends_units_to_different_places():
    s = Sweep(size=3)
    at = {t: (20.0, 20.0) for t in range(1, 9)}
    first = s.targets(at, 3, ENEMY_START, EXPANSIONS, 0.0)
    assert len(first) == 3 and len(set(first.values())) == 3
    # The same units keep going, and one that died is replaced.
    again = s.targets(at, 3, ENEMY_START, EXPANSIONS, 1.0)
    assert again == first
    lost = next(iter(first))
    left = {t: p for t, p in at.items() if t != lost}
    after = s.targets(left, 3, ENEMY_START, EXPANSIONS, 2.0)
    assert len(after) == 3 and lost not in after
    assert set(after.values()) == set(first.values())


def test_the_sweep_leaves_a_small_army_together():
    assert Sweep().targets({1: (0.0, 0.0)}, 0, ENEMY_START, EXPANSIONS, 0.0) == {}


def test_the_army_walks_just_ahead_of_its_tanks():
    from bot.tactics.army import ahead_of_tanks

    tanks = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 0.0]])
    assert ahead_of_tanks(tanks, (101.0, 0.0), lead=5.0) == (6.0, 0.0)
    assert ahead_of_tanks(tanks, (3.0, 0.0), lead=5.0) == (3.0, 0.0)
    assert ahead_of_tanks(tanks[:0], (50.0, 9.0)) == (50.0, 9.0)


def test_who_is_built_after_a_convoy_has_left_waits_for_the_next():
    from bot.tactics.army import Role, Squads

    squads = Squads(join_radius=5.0, batch=3)
    squads.whole_convoys = True
    main = [(100.0, 100.0)] * 4
    squads.update([1, 2, 3, 4], np.array(main), attacking=True)
    home = lambda n: [(0.0, 0.0)] * n
    roles, _ = squads.update([1, 2, 3, 4, 5, 6, 7], np.array(main + home(3)), attacking=True)
    assert roles[4:] == [Role.CONVOY] * 3
    roles, _ = squads.update([1, 2, 3, 4, 5, 6, 7, 8], np.array(main + home(4)), attacking=True)
    assert roles[4:] == [Role.CONVOY] * 3 + [Role.HOLD]
    roles, _ = squads.update(list(range(1, 11)), np.array(main + home(6)), attacking=True)
    assert roles[4:] == [Role.CONVOY] * 6


def test_a_raid_calls_back_only_the_nearest_units_that_can_beat_it():
    from bot.tactics.army import home_guard

    xy = np.array([[50.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]])
    supply = np.array([6.0, 3.0, 3.0, 3.0])
    free = np.array([True, True, False, True])
    assert home_guard([1, 2, 3, 4], xy, supply, free, (0.0, 0.0), 4.0) == {2, 4}
    assert home_guard([1, 2, 3, 4], xy, supply, free, (0.0, 0.0), 0.0) == set()


def test_an_army_thrown_out_of_the_enemy_main_gathers_before_the_next_attack():
    pytest.importorskip("sc2")
    from bot.hybrid_bot import TerranHybridBot
    from bot.macro.build_order import Intent

    bot = TerranHybridBot(micro_mode="scripted")
    nobody = np.zeros(0, dtype=bool)

    def march(stance):
        bot._stance = stance
        bot._march_army([], np.zeros((0, 2)), nobody, nobody, None, None)
        return bot._broke_in

    bot._broke_in = True
    assert march(Intent.DEFEND), "called home, not beaten"
    assert not march(Intent.RALLY)
