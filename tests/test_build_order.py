"""Tests for the macro decision layer.

Macro quality dominates ladder results for a bot like this, and a full game is
minutes long, so being able to interrogate the build order in milliseconds is
what makes iterating on it practical at all.
"""

from __future__ import annotations

import pytest

from bot.macro.build_order import Intent, MacroConfig, MacroPlanner, MacroState


def state(**kw) -> MacroState:
    """A mid-early-game baseline that individual tests perturb."""
    base = dict(
        minerals=500, vespene=100,
        supply_used=30, supply_cap=46, supply_left=16,
        workers=20, ideal_workers=22, bases=1,
        barracks=2, refineries=1, techlabs=1,
        army_supply=10.0, marines=8, marauders=0,
        has_orbital=True, game_seconds=300.0, enemy_base_known=True,
    )
    base.update(kw)
    return MacroState(**base)


@pytest.fixture()
def planner() -> MacroPlanner:
    return MacroPlanner()


# --------------------------------------------------------------------------
# supply
# --------------------------------------------------------------------------


def test_builds_supply_when_nearly_blocked(planner: MacroPlanner):
    assert Intent.BUILD_SUPPLY in planner.plan(state(supply_left=2))


def test_does_not_build_supply_with_plenty_spare(planner: MacroPlanner):
    assert Intent.BUILD_SUPPLY not in planner.plan(state(supply_left=16))


def test_supply_is_the_first_priority(planner: MacroPlanner):
    """Being supply-blocked stalls everything else, so it outranks production."""
    plan = planner.plan(state(supply_left=0, workers=5))
    assert plan[0] is Intent.BUILD_SUPPLY


def test_stops_building_supply_at_the_200_cap(planner: MacroPlanner):
    assert Intent.BUILD_SUPPLY not in planner.plan(state(supply_cap=200, supply_left=0))


def test_caps_concurrent_supply_depots(planner: MacroPlanner):
    """Otherwise a large bank gets spent entirely on Depots in one step."""
    assert Intent.BUILD_SUPPLY in planner.plan(state(supply_left=0, supply_depots_pending=1))
    assert Intent.BUILD_SUPPLY not in planner.plan(state(supply_left=0, supply_depots_pending=2))


# --------------------------------------------------------------------------
# workers
# --------------------------------------------------------------------------


def test_trains_workers_below_the_ideal_count(planner: MacroPlanner):
    assert Intent.TRAIN_WORKER in planner.plan(state(workers=12, ideal_workers=22))


def test_stops_training_workers_at_saturation(planner: MacroPlanner):
    assert Intent.TRAIN_WORKER not in planner.plan(state(workers=22, ideal_workers=22))


def test_respects_the_absolute_worker_ceiling(planner: MacroPlanner):
    """Past ~44 workers extra SCVs cost more than they mine."""
    plan = planner.plan(state(workers=44, ideal_workers=70, bases=3))
    assert Intent.TRAIN_WORKER not in plan


def test_falls_back_to_a_per_base_estimate_when_ideal_is_unknown(planner: MacroPlanner):
    """``ideal_workers`` is 0 on the very first frames before the game reports it."""
    assert Intent.TRAIN_WORKER in planner.plan(state(workers=10, ideal_workers=0, bases=1))
    assert Intent.TRAIN_WORKER not in planner.plan(state(workers=22, ideal_workers=0, bases=1))


# --------------------------------------------------------------------------
# production buildings
# --------------------------------------------------------------------------


def test_builds_barracks_up_to_the_target(planner: MacroPlanner):
    assert Intent.BUILD_BARRACKS in planner.plan(state(barracks=1))
    assert Intent.BUILD_BARRACKS not in planner.plan(state(barracks=3))


def test_counts_pending_barracks_against_the_target(planner: MacroPlanner):
    """Without this the bot queues five Barracks in five consecutive frames."""
    assert Intent.BUILD_BARRACKS not in planner.plan(state(barracks=1, barracks_pending=2))


def test_a_second_base_raises_the_barracks_target(planner: MacroPlanner):
    assert Intent.BUILD_BARRACKS in planner.plan(state(bases=2, barracks=3))


def test_builds_one_refinery_and_no_more(planner: MacroPlanner):
    assert Intent.BUILD_REFINERY in planner.plan(state(barracks=1, refineries=0))
    assert Intent.BUILD_REFINERY not in planner.plan(state(barracks=1, refineries=1))


def test_no_refinery_before_a_barracks(planner: MacroPlanner):
    """Gas with nothing to spend it on delays the first Marines."""
    assert Intent.BUILD_REFINERY not in planner.plan(state(barracks=0, refineries=0))


# --------------------------------------------------------------------------
# expansion
# --------------------------------------------------------------------------


def test_expands_once_supply_justifies_it(planner: MacroPlanner):
    assert Intent.EXPAND in planner.plan(state(supply_used=19, bases=1))


def test_does_not_expand_too_early(planner: MacroPlanner):
    assert Intent.EXPAND not in planner.plan(state(supply_used=14, bases=1))


def test_does_not_queue_a_second_expansion_while_one_is_building(planner: MacroPlanner):
    assert Intent.EXPAND not in planner.plan(state(supply_used=40, bases=1, bases_pending=1))


def test_stops_expanding_at_the_base_limit(planner: MacroPlanner):
    assert Intent.EXPAND not in planner.plan(state(supply_used=60, bases=3))


# --------------------------------------------------------------------------
# tech and upgrades
# --------------------------------------------------------------------------


def test_upgrades_to_orbital_command_once_a_barracks_exists(planner: MacroPlanner):
    assert Intent.UPGRADE_ORBITAL in planner.plan(state(has_orbital=False, barracks=1))


def test_does_not_upgrade_orbital_before_a_barracks(planner: MacroPlanner):
    """Rushing the Orbital delays the first Marines and loses to early pressure."""
    assert Intent.UPGRADE_ORBITAL not in planner.plan(state(has_orbital=False, barracks=0))


def test_builds_a_techlab_after_two_barracks(planner: MacroPlanner):
    assert Intent.BUILD_TECHLAB in planner.plan(state(barracks=2, techlabs=0))


def test_researches_combat_shield_before_stimpack(planner: MacroPlanner):
    """Combat Shield is the better first upgrade: +10 HP applies immediately and
    unconditionally, whereas Stim needs micro to pay off."""
    plan = planner.plan(
        state(techlabs=1, stimpack_done=False, combat_shield_done=False)
    )
    assert plan.index(Intent.RESEARCH_COMBAT_SHIELD) < plan.index(Intent.RESEARCH_STIMPACK)


def test_does_not_re_research_a_finished_upgrade(planner: MacroPlanner):
    plan = planner.plan(state(stimpack_done=True, combat_shield_done=True))
    assert Intent.RESEARCH_STIMPACK not in plan
    assert Intent.RESEARCH_COMBAT_SHIELD not in plan


def test_does_not_re_research_an_in_progress_upgrade(planner: MacroPlanner):
    plan = planner.plan(state(stimpack_pending=True, combat_shield_pending=True))
    assert Intent.RESEARCH_STIMPACK not in plan
    assert Intent.RESEARCH_COMBAT_SHIELD not in plan


def test_no_upgrades_without_a_techlab(planner: MacroPlanner):
    plan = planner.plan(state(techlabs=0, stimpack_done=False, combat_shield_done=False))
    assert Intent.RESEARCH_STIMPACK not in plan
    assert Intent.RESEARCH_COMBAT_SHIELD not in plan


# --------------------------------------------------------------------------
# army composition
# --------------------------------------------------------------------------


def test_trains_marines_whenever_a_barracks_exists(planner: MacroPlanner):
    assert Intent.TRAIN_MARINE in planner.plan(state(barracks=1))


def test_trains_no_army_without_a_barracks(planner: MacroPlanner):
    plan = planner.plan(state(barracks=0, barracks_pending=1))
    assert Intent.TRAIN_MARINE not in plan
    assert Intent.TRAIN_MARAUDER not in plan


def test_mixes_in_marauders_up_to_the_ratio(planner: MacroPlanner):
    assert Intent.TRAIN_MARAUDER in planner.plan(state(marines=10, marauders=0, vespene=100))
    assert Intent.TRAIN_MARAUDER not in planner.plan(state(marines=6, marauders=6, vespene=100))


def test_falls_back_to_marines_when_gas_is_short(planner: MacroPlanner):
    """Stalling production on gas is worse than a slightly worse unit mix."""
    plan = planner.plan(state(marines=10, marauders=0, vespene=0))
    assert Intent.TRAIN_MARAUDER not in plan
    assert Intent.TRAIN_MARINE in plan


def test_no_marauders_without_a_techlab(planner: MacroPlanner):
    assert Intent.TRAIN_MARAUDER not in planner.plan(state(techlabs=0, vespene=200))


# --------------------------------------------------------------------------
# stance
# --------------------------------------------------------------------------


def test_attacks_with_a_big_enough_army(planner: MacroPlanner):
    assert Intent.ATTACK in planner.plan(state(army_supply=30.0))


def test_gathers_instead_of_attacking_with_a_small_army(planner: MacroPlanner):
    plan = planner.plan(state(army_supply=6.0))
    assert Intent.ATTACK not in plan
    assert Intent.RALLY in plan


def test_stance_has_hysteresis_between_the_thresholds():
    """Between retreat and attack supply the army must neither push nor flee.

    Without a dead band the army oscillates at the boundary and spends the game
    walking back and forth instead of fighting.
    """
    planner = MacroPlanner(MacroConfig(attack_army_supply=22.0, retreat_army_supply=8.0))
    plan = planner.plan(state(army_supply=15.0))
    assert Intent.ATTACK not in plan
    assert Intent.RALLY in plan


def test_defends_when_the_base_is_under_attack(planner: MacroPlanner):
    plan = planner.plan(state(enemy_in_our_base=True, army_supply=40.0))
    assert Intent.DEFEND in plan
    assert Intent.ATTACK not in plan, "defence must pre-empt a push"


def test_defence_does_not_stop_production(planner: MacroPlanner):
    """Cutting production while defending loses the game even if the base holds."""
    plan = planner.plan(state(enemy_in_our_base=True, workers=10, supply_left=1))
    assert Intent.TRAIN_MARINE in plan
    assert Intent.BUILD_SUPPLY in plan
    assert Intent.TRAIN_WORKER in plan


# --------------------------------------------------------------------------
# scouting and general invariants
# --------------------------------------------------------------------------


def test_scouts_when_the_enemy_base_is_still_unknown(planner: MacroPlanner):
    assert Intent.SCOUT in planner.plan(state(enemy_base_known=False, game_seconds=90.0))


def test_does_not_scout_before_the_configured_time(planner: MacroPlanner):
    assert Intent.SCOUT not in planner.plan(state(enemy_base_known=False, game_seconds=10.0))


def test_does_not_scout_once_the_enemy_base_is_found(planner: MacroPlanner):
    assert Intent.SCOUT not in planner.plan(state(enemy_base_known=True, game_seconds=600.0))


def test_plan_always_ends_with_exactly_one_stance(planner: MacroPlanner):
    """The executor relies on the last entry being the stance."""
    stances = {Intent.ATTACK, Intent.DEFEND, Intent.RALLY}
    for kw in (
        dict(),
        dict(army_supply=40.0),
        dict(army_supply=1.0),
        dict(enemy_in_our_base=True),
        dict(supply_left=0, workers=1, barracks=0),
    ):
        plan = planner.plan(state(**kw))
        assert plan[-1] in stances


def test_opening_frame_produces_a_sensible_plan(planner: MacroPlanner):
    """Game start: 12 workers, one base, nothing built, no money."""
    opening = MacroState(
        minerals=50, vespene=0, supply_used=12, supply_cap=15, supply_left=3,
        workers=12, ideal_workers=16, bases=1, game_seconds=0.0,
    )
    plan = planner.plan(opening)
    assert Intent.BUILD_SUPPLY in plan
    assert Intent.TRAIN_WORKER in plan
    assert Intent.BUILD_BARRACKS in plan
    assert Intent.TRAIN_MARINE not in plan, "no Barracks yet"
    assert plan[-1] is Intent.RALLY


def test_plan_never_repeats_an_intent(planner: MacroPlanner):
    """A duplicate would make the executor spend twice for one thing."""
    for kw in (dict(), dict(enemy_in_our_base=True), dict(army_supply=40.0)):
        plan = planner.plan(state(**kw))
        non_stance = [i for i in plan if i not in {Intent.ATTACK, Intent.DEFEND, Intent.RALLY}]
        assert len(non_stance) == len(set(non_stance))


def test_can_afford_reads_the_price_table(planner: MacroPlanner):
    s = state(minerals=100, vespene=0)
    assert planner.can_afford(s, "BARRACKS") is False
    assert planner.can_afford(s, "SUPPLYDEPOT") is True
    assert planner.can_afford(s, "MARAUDER") is False, "needs 25 gas"
