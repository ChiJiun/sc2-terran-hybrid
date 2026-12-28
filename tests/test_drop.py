"""Drops: the way round and when to leave. No StarCraft II needed."""

from __future__ import annotations

import math

import pytest

from bot.tactics.drop import (
    EDGE_INSET, FLY_SECONDS, LOAD_SECONDS, PICKUP_SECONDS, QUIET_SECONDS, RAID_SECONDS,
    DropPlan, Phase, edge_route, landing, pick_hall,
)

AREA = (10.0, 20.0, 150.0, 140.0)


def report(**changes):
    usual = dict(ships=2, aboard=16, on_ground=0, ship_health=1.0, at_goal=False, can_land=False, at_home=False,
                 team_supply=16.0, defenders=0.0, prey=True)
    return {**usual, **changes}


def raiding(now=100.0):
    plan = DropPlan(16, 0.0)
    plan.update(5.0, **report())
    assert plan.update(now, **report(at_goal=True)) is Phase.RAID
    return plan


@pytest.mark.parametrize("start, goal", [
    ((30, 30), (130, 130)), ((130, 130), (30, 30)), ((30, 120), (140, 40)), ((20, 60), (20, 100)),
    ((80, 25), (80, 135)), ((12, 22), (148, 138)),
])
def test_the_route_keeps_to_the_edge_until_the_goal(start, goal):
    route = edge_route(start, goal, AREA)
    assert route[-1] == goal
    left, bottom, right, top = (AREA[0] + EDGE_INSET, AREA[1] + EDGE_INSET, AREA[2] - EDGE_INSET, AREA[3] - EDGE_INSET)
    for x, y in route[:-1]:
        assert left <= x <= right and bottom <= y <= top
        assert x in (left, right) or y in (bottom, top)
    for (ax, ay), (bx, by) in zip(route[:-1], route[1:-1]):
        assert ax == bx or ay == by, "a leg cuts across the map"
    legs = sum(math.dist(a, b) for a, b in zip(route[:-1], route[1:-1]))
    assert legs <= (right - left) + (top - bottom) + 1e-6, "went the long way round"


def test_two_bases_on_the_same_edge_need_no_corner():
    assert len(edge_route((20, 60), (20, 100), AREA)) == 3


def test_it_lands_among_the_workers_of_the_base_far_from_our_army():
    assert pick_hall([(100, 100), (140, 60)], [0, 0], (90, 110)) == (140, 60)
    assert pick_hall([(100, 100), (140, 60)], [0, 3], (90, 110)) == (100, 100)
    x, y = landing((100, 100), [(107, 100), (107, 103), (107, 97)])
    assert x == pytest.approx(104.5) and y == pytest.approx(100)
    assert landing((100, 100), []) == (100, 100)


def test_it_sets_off_full_or_after_a_while_with_most_and_otherwise_not_at_all():
    assert DropPlan(16, 0.0).update(5.0, **report(aboard=15, on_ground=1)) is Phase.LOAD
    assert DropPlan(16, 0.0).update(5.0, **report()) is Phase.FLY
    late = LOAD_SECONDS + 1
    assert DropPlan(16, 0.0).update(late, **report(aboard=12, on_ground=4)) is Phase.FLY
    assert DropPlan(16, 0.0).update(late, **report(aboard=6, on_ground=10)) is Phase.HOME


def test_ships_shot_up_on_the_way_turn_back():
    plan = DropPlan(16, 0.0)
    plan.update(5.0, **report())
    assert plan.update(20.0, **report(ship_health=0.3)) is Phase.HOME


def test_ships_shot_up_over_the_enemy_base_put_the_team_down():
    plan = DropPlan(16, 0.0)
    plan.update(5.0, **report())
    assert plan.update(40.0, **report(ship_health=0.3, can_land=True)) is Phase.RAID
    assert plan.update(41.0, **report(ship_health=0.3, aboard=8, on_ground=8)) is Phase.RAID


def test_it_leaves_when_the_defenders_are_too_many_but_not_for_a_few():
    plan = raiding()
    assert plan.update(105.0, **report(aboard=0, on_ground=16, defenders=10.0)) is Phase.RAID
    assert plan.update(106.0, **report(aboard=0, on_ground=16, defenders=30.0)) is Phase.PICKUP
    assert plan.update(108.0, **report(aboard=16)) is Phase.HOME
    assert plan.update(150.0, **report(aboard=0, on_ground=16, at_home=True)) is Phase.DONE


def test_it_leaves_when_there_is_nothing_left_to_kill_and_never_stays_for_ever():
    plan = raiding()
    ground = dict(aboard=0, on_ground=16)
    assert plan.update(102.0, **report(**ground, prey=False)) is Phase.RAID
    assert plan.update(101.0 + QUIET_SECONDS, **report(**ground, prey=False)) is Phase.PICKUP
    plan = raiding()
    assert plan.update(101.0 + RAID_SECONDS, **report(**ground)) is Phase.PICKUP


def test_those_left_behind_do_not_keep_the_ships():
    plan = raiding()
    plan.update(106.0, **report(aboard=0, on_ground=16, defenders=40.0))
    assert plan.update(107.0 + PICKUP_SECONDS, **report(aboard=9, on_ground=2)) is Phase.HOME


@pytest.mark.parametrize("gone", [dict(ships=0), dict(aboard=0, on_ground=0)])
def test_it_is_over_without_ships_or_without_a_team(gone):
    assert raiding().update(110.0, **report(**gone)) is Phase.DONE


def test_a_flight_that_gets_nowhere_ends():
    plan = DropPlan(16, 0.0)
    plan.update(5.0, **report())
    assert plan.update(6.0 + FLY_SECONDS, **report()) is Phase.HOME
    assert plan.update(8.0 + 2 * FLY_SECONDS, **report()) is Phase.DONE
