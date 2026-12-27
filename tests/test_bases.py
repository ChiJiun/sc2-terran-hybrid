"""Where the next base goes, and that the planner never gives up on having one."""

from __future__ import annotations

import itertools
from dataclasses import replace

import pytest

from bot.macro.bases import Site, rank_sites
from bot.macro.build_order import OPENINGS, Intent, MacroPlanner, MacroState

NEAR, MID, FAR = Site(20, 0, 25, 8), Site(40, 0, 50, 8), Site(80, 0, 95, 8)


def test_the_nearest_spot_comes_first():
    assert rank_sites([FAR, NEAR, MID], [], {}, 0.0) == [NEAR, MID, FAR]


def test_a_spot_without_minerals_is_not_a_base():
    assert rank_sites([Site(20, 0, 25, 0), MID], [], {}, 0.0) == [MID]


def test_a_spot_next_to_the_enemy_is_left_out():
    assert rank_sites([NEAR, MID], [(22.0, 3.0)], {}, 0.0) == [MID]


def test_a_spot_we_keep_failing_to_take_goes_last_for_a_while():
    tries = {(20, 0): [100.0, 130.0]}
    assert rank_sites([NEAR, MID], [], tries, 140.0) == [MID, NEAR]
    assert rank_sites([NEAR, MID], [], {(20, 0): [130.0]}, 140.0) == [NEAR, MID]
    assert rank_sites([NEAR, MID], [], tries, 260.0) == [NEAR, MID]


BASES = [(b, d) for b in (1, 2, 3, 4, 5, 6) for d in range(1, b + 1) if b - d < 5]


@pytest.mark.parametrize("opening", sorted(OPENINGS))
def test_a_base_that_runs_dry_is_replaced_whatever_else_is_going_on(opening):
    """Walks every combination below through the real planner.

    Out of minerals with no new base on the way is a dead end: the only
    excuse is an attack we could lose to."""
    for (bases, dry), raid, rush, workers, supply, army, seconds in itertools.product(
        BASES, (0.0, 2.0, 9.0), (False, True), (8, 30, 66), (40, 120, 200),
        (0.0, 20.0, 90.0), (240.0, 600.0, 1500.0),
    ):
        planner = MacroPlanner(replace(OPENINGS[opening]))
        s = MacroState(
            minerals=2000, vespene=500, supply_used=supply, supply_cap=200,
            supply_left=200 - supply, workers=workers, ideal_workers=16 * (bases - dry),
            bases=bases, bases_mined_out=dry, barracks=3, supply_depots=12,
            army_supply=army, enemy_in_our_base=raid > 0, base_threat_supply=raid,
            game_seconds=seconds, enemy_army_supply_known=60.0 if rush else 0.0,
        )
        intents = planner.plan(s)
        assert Intent.EXPAND in intents or planner.is_emergency(s), s
