"""Tests for the macro decision layer.

Macro quality dominates ladder results for a bot like this, and a full game is
minutes long, so being able to interrogate the build order in milliseconds is
what makes iterating on it practical at all.
"""

from __future__ import annotations

import pytest

from bot.macro.build_order import (
    DEFAULT_PRICES,
    STANCES,
    Intent,
    MacroConfig,
    MacroPlanner,
    MacroState,
)


def state(**kw) -> MacroState:
    """A two-base mid-game baseline that individual tests perturb.

    Deliberately "quiet": supply is fine, workers are saturated, nothing is
    idle. A test then switches on exactly the condition it is about.
    """
    base = dict(
        minerals=450, vespene=200,
        supply_used=60, supply_cap=100, supply_left=40,
        workers=32, ideal_workers=32, bases=2,
        supply_depots=6, refineries=2, bunkers=1,
        barracks=3, barracks_reactors=2, barracks_techlabs=1,
        factories=1, starports=1, medivacs=2,
        army_supply=10.0, marines=8, marauders=1,
        stimpack_done=True, combat_shield_done=True, concussive_done=True,
        game_seconds=200.0, enemy_base_known=True,
    )
    base.update(kw)
    return MacroState(**base)


def opening(**kw) -> MacroState:
    """Game start: 12 workers, one base, nothing built."""
    base = dict(
        minerals=50, vespene=0, supply_used=12, supply_cap=15, supply_left=3,
        workers=12, ideal_workers=16, bases=1, townhalls_idle=1, game_seconds=0.0,
    )
    base.update(kw)
    return MacroState(**base)


@pytest.fixture()
def planner() -> MacroPlanner:
    return MacroPlanner()


# --------------------------------------------------------------------------
# supply
# --------------------------------------------------------------------------


def test_first_depot_waits_for_14_supply(planner: MacroPlanner):
    """Earlier than that it only delays the SCVs that pay for everything else."""
    assert Intent.BUILD_SUPPLY not in planner.plan(opening(supply_used=13, minerals=100))
    assert Intent.BUILD_SUPPLY in planner.plan(opening(supply_used=14, minerals=100))


@pytest.mark.parametrize("cap", [9, 11, 13, 14])
def test_first_depot_is_built_when_the_cap_is_below_the_opening_timing(
    planner: MacroPlanner, cap: int
):
    """A start at 8/13 never reaches 14 supply. Waiting for it left the bot at
    13/13 with one Command Center and a growing bank for the whole game."""
    early = opening(supply_used=cap - 2, supply_cap=cap, supply_left=2, minerals=100)
    assert Intent.BUILD_SUPPLY not in planner.plan(early)
    for used in (cap - 1, cap):
        s = opening(supply_used=used, supply_cap=cap, supply_left=cap - used, minerals=100)
        assert planner.depots_wanted(s) == 1
        assert Intent.BUILD_SUPPLY in planner.plan(s)


def test_first_depot_is_built_once_however_the_game_started(planner: MacroPlanner):
    """Walk the supply up from several starts: exactly one Depot is asked for
    before the cap is hit, and none once it is on the way."""
    for start, cap in ((8, 13), (12, 15), (6, 10), (15, 15)):
        asked_at = None
        for used in range(start, cap + 1):
            s = opening(supply_used=used, supply_cap=cap, supply_left=cap - used)
            if planner.depots_wanted(s):
                asked_at = used
                break
        assert asked_at is not None and asked_at <= cap, (start, cap)
        started = opening(supply_used=asked_at, supply_cap=cap, supply_left=cap - asked_at,
                          supply_depots_pending=1)
        assert planner.depots_wanted(started) == 0


def test_does_not_build_supply_with_plenty_spare(planner: MacroPlanner):
    assert Intent.BUILD_SUPPLY not in planner.plan(state(supply_left=40))


def test_supply_is_the_first_priority(planner: MacroPlanner):
    """Being supply-blocked stalls everything else, so it outranks production."""
    plan = planner.plan(state(supply_used=99, supply_cap=100, supply_left=1, barracks_slots_free=5))
    assert plan[0] is Intent.BUILD_SUPPLY


def test_stops_building_supply_at_the_200_cap(planner: MacroPlanner):
    assert Intent.BUILD_SUPPLY not in planner.plan(
        state(supply_used=200, supply_cap=200, supply_left=0)
    )


def test_supply_is_predicted_from_production_not_from_supply_left(planner: MacroPlanner):
    """The baseline waited for ``supply_left < 4`` and sat supply-blocked for a
    minute with three Barracks. Eight slots left is plenty for one Barracks and
    far too few for eight."""
    few = state(supply_used=92, supply_cap=100, supply_left=8, bases=1, barracks=1,
                barracks_reactors=0, barracks_techlabs=0)
    many = state(supply_used=92, supply_cap=100, supply_left=8, bases=3, barracks=8,
                 barracks_reactors=5, barracks_techlabs=3)
    assert planner.depots_wanted(few) == 0
    assert planner.depots_wanted(many) >= 2


def test_pending_depots_count_towards_the_prediction(planner: MacroPlanner):
    s = dict(supply_used=92, supply_cap=100, supply_left=8, bases=3, barracks=8,
             barracks_reactors=5, barracks_techlabs=3)
    without = planner.depots_wanted(state(**s))
    with_one = planner.depots_wanted(state(**s, supply_depots_pending=1))
    assert with_one == without - 1


def test_caps_concurrent_supply_depots(planner: MacroPlanner):
    """Otherwise a large bank gets spent entirely on Depots in one step."""
    s = dict(supply_used=100, supply_cap=100, supply_left=0, bases=3, barracks=10,
             barracks_reactors=10)
    cap = planner.cfg.max_supply_pending
    assert planner.depots_wanted(state(**s)) <= cap
    assert planner.depots_wanted(state(**s, supply_depots_pending=cap)) == 0


def test_reacts_when_already_supply_blocked(planner: MacroPlanner):
    """If the prediction was wrong, a Depot still goes down."""
    s = state(supply_used=100, supply_cap=100, supply_left=0, bases=0, barracks=0,
              barracks_reactors=0, barracks_techlabs=0)
    assert planner.depots_wanted(s) == 1


# --------------------------------------------------------------------------
# workers
# --------------------------------------------------------------------------


def test_trains_workers_below_the_ideal_count(planner: MacroPlanner):
    plan = planner.plan(state(workers=30, ideal_workers=38, townhalls_idle=2))
    assert plan.count(Intent.TRAIN_WORKER) == 2


def test_one_worker_per_idle_townhall(planner: MacroPlanner):
    plan = planner.plan(state(workers=10, ideal_workers=38, townhalls_idle=1))
    assert plan.count(Intent.TRAIN_WORKER) == 1


def test_stops_training_workers_at_saturation(planner: MacroPlanner):
    assert Intent.TRAIN_WORKER not in planner.plan(
        state(workers=38, ideal_workers=38, townhalls_idle=2)
    )


def test_keeps_training_workers_for_a_base_under_construction(planner: MacroPlanner):
    """The baseline stopped at 16 SCVs until the expansion *finished*, which is
    why it sat on 20 workers at seven minutes."""
    s = opening(workers=19, ideal_workers=19, bases_pending=1, minerals=200)
    assert Intent.TRAIN_WORKER in planner.plan(s)


def test_respects_the_absolute_worker_ceiling(planner: MacroPlanner):
    cfg = MacroConfig()
    plan = planner.plan(state(workers=cfg.max_workers, ideal_workers=90, bases=4, townhalls_idle=4))
    assert Intent.TRAIN_WORKER not in plan


def test_falls_back_to_a_per_base_estimate_when_ideal_is_unknown(planner: MacroPlanner):
    """``ideal_workers`` is 0 on the very first frames before the game reports it."""
    assert planner.worker_target(opening(ideal_workers=0)) == planner.cfg.workers_per_base


def test_a_morphing_command_center_does_not_also_train(planner: MacroPlanner):
    s = opening(minerals=400, barracks=1, plain_command_centers_idle=1, townhalls_idle=1,
                supply_depots=1, supply_cap=23, supply_left=7, supply_used=16)
    plan = planner.plan(s)
    assert Intent.UPGRADE_ORBITAL in plan
    assert Intent.TRAIN_WORKER not in plan


def test_mules_are_called_for_every_energy_charge(planner: MacroPlanner):
    assert planner.plan(state(orbital_energy_charges=2)).count(Intent.CALL_MULE) == 2
    assert Intent.CALL_MULE not in planner.plan(state(orbital_energy_charges=0))


# --------------------------------------------------------------------------
# the budget
# --------------------------------------------------------------------------


def _cost(plan: list[Intent], s: MacroState) -> tuple[int, int]:
    keys = {
        Intent.TRAIN_WORKER: "SCV", Intent.BUILD_SUPPLY: "SUPPLYDEPOT",
        Intent.BUILD_BARRACKS: "BARRACKS", Intent.BUILD_REFINERY: "REFINERY",
        Intent.BUILD_FACTORY: "FACTORY", Intent.BUILD_ENGINEERING_BAY: "ENGINEERINGBAY",
        Intent.BUILD_ARMORY: "ARMORY", Intent.EXPAND: "COMMANDCENTER",
        Intent.UPGRADE_ORBITAL: "ORBITALCOMMAND", Intent.BUILD_TECHLAB: "TECHLAB",
        Intent.BUILD_REACTOR: "REACTOR", Intent.RESEARCH_STIMPACK: "STIMPACK",
        Intent.RESEARCH_COMBAT_SHIELD: "COMBATSHIELD", Intent.RESEARCH_CONCUSSIVE: "CONCUSSIVE",
        Intent.TRAIN_MARINE: "MARINE", Intent.TRAIN_MARAUDER: "MARAUDER",
        Intent.RESEARCH_INFANTRY_WEAPONS: f"INFANTRYWEAPONS{s.infantry_weapons_level + 1}",
        Intent.RESEARCH_INFANTRY_ARMOR: f"INFANTRYARMOR{s.infantry_armor_level + 1}",
    }
    m = sum(s.prices[keys[i]][0] for i in plan if i in keys)
    g = sum(s.prices[keys[i]][1] for i in plan if i in keys)
    return m, g


BUSY = dict(
    townhalls_idle=2, workers=20, barracks_slots_free=5, barracks_techlab_slots_free=1,
    barracks_bare_idle=0, techlabs_idle=1, stimpack_done=False, combat_shield_done=False,
    engineering_bays=1, engineering_bays_idle=1, orbital_energy_charges=1,
    plain_command_centers_idle=1,
)


@pytest.mark.parametrize("minerals", [0, 40, 120, 260, 500, 2000])
@pytest.mark.parametrize("vespene", [0, 30, 110, 600])
def test_a_plan_never_spends_more_than_we_have(planner: MacroPlanner, minerals, vespene):
    """Every emitted intent is affordable given the ones before it, which is
    what lets the executor issue them in order without re-checking priorities."""
    s = state(minerals=minerals, vespene=vespene, **BUSY)
    m, g = _cost(planner.plan(s), s)
    assert m <= minerals and g <= vespene


def test_saving_for_an_expansion_stops_cheaper_spending(planner: MacroPlanner):
    """Without a reservation the Command Center never happens: Marines at 50
    minerals always spend the money first. This is the baseline's 6-minute
    natural."""
    s = opening(minerals=300, supply_used=19, supply_cap=23, supply_left=4, supply_depots=1,
                barracks=1, barracks_slots_free=1, workers=19, ideal_workers=19, townhalls_idle=0)
    plan = planner.plan(s)
    assert planner.should_expand(s)
    assert Intent.EXPAND not in plan, "cannot afford it yet"
    assert Intent.TRAIN_MARINE not in plan, "the minerals are being saved"


def test_the_expansion_is_bought_as_soon_as_it_is_affordable(planner: MacroPlanner):
    s = opening(minerals=500, supply_used=19, supply_cap=23, supply_left=4, supply_depots=1,
                barracks=1, barracks_slots_free=1, workers=19, ideal_workers=19, townhalls_idle=0)
    plan = planner.plan(s)
    assert plan[:2] == [Intent.BUILD_SUPPLY, Intent.EXPAND], "the Depot still comes first"


def test_a_gas_shortage_does_not_freeze_minerals(planner: MacroPlanner):
    """Waiting on gas for Stim must not stop Marines, which cost none."""
    s = state(minerals=300, vespene=20, techlabs_idle=1, stimpack_done=False,
              barracks_slots_free=2)
    plan = planner.plan(s)
    assert Intent.RESEARCH_STIMPACK not in plan
    assert plan.count(Intent.TRAIN_MARINE) == 2


def test_reserved_gas_is_not_spent_on_marauders(planner: MacroPlanner):
    s = state(minerals=600, vespene=90, techlabs_idle=1, stimpack_done=False,
              barracks_slots_free=1, barracks_techlab_slots_free=1, marines=10, marauders=0)
    plan = planner.plan(s)
    assert Intent.TRAIN_MARAUDER not in plan, "that gas is Stim's"
    assert Intent.TRAIN_MARINE in plan


# --------------------------------------------------------------------------
# production buildings
# --------------------------------------------------------------------------


def test_one_barracks_before_the_expansion(planner: MacroPlanner):
    s = opening(minerals=200, supply_used=16, supply_depots=1, supply_cap=23, supply_left=7)
    plan = planner.plan(s)
    assert plan.count(Intent.BUILD_BARRACKS) == 1
    assert Intent.TRAIN_WORKER in plan, "SCV production never pauses for a building"
    built = opening(minerals=150, supply_used=18, supply_depots=1, supply_cap=23, supply_left=5,
                    barracks_pending=1)
    assert Intent.BUILD_BARRACKS not in planner.plan(built)


def test_more_barracks_once_the_expansion_is_down(planner: MacroPlanner):
    s = opening(minerals=300, bases_pending=1, barracks=1, supply_depots=1, bunkers=1,
                supply_cap=23, supply_left=3, supply_used=20)
    assert planner.barracks_target(s) == planner.cfg.two_base_barracks
    assert Intent.BUILD_BARRACKS in planner.plan(s)


def test_stops_waiting_for_the_expansion_if_it_is_badly_late(planner: MacroPlanner):
    """Pinned on one base by an attack: production, not a build-order stall."""
    s = opening(barracks=1, game_seconds=300.0)
    assert planner.barracks_target(s) == planner.cfg.one_base_barracks_late


def test_counts_pending_barracks_against_the_target(planner: MacroPlanner):
    """Without this the bot queues five Barracks in five consecutive frames."""
    assert Intent.BUILD_BARRACKS not in planner.plan(state(barracks=1, barracks_pending=2))


def test_limits_how_many_barracks_start_at_once(planner: MacroPlanner):
    s = state(bases=3, barracks=3, minerals=2000)
    assert planner.barracks_wanted(s) == planner.cfg.max_barracks_pending


def test_barracks_scale_with_bases(planner: MacroPlanner):
    two = planner.barracks_target(state(bases=2, workers=30))
    two_late = planner.barracks_target(state(bases=2, workers=40))
    three = planner.barracks_target(state(bases=3, workers=50))
    assert two < two_late < three


def test_floating_minerals_buy_an_extra_barracks(planner: MacroPlanner):
    """All production busy and money piling up means too little production."""
    s = state(bases=3, barracks=8, barracks_slots_free=0, minerals=900)
    assert planner.barracks_target(s) == 9
    assert planner.barracks_target(state(bases=3, barracks=8, barracks_slots_free=2, minerals=900)) == 8


def test_never_exceeds_the_barracks_ceiling(planner: MacroPlanner):
    cfg = planner.cfg
    s = state(bases=4, barracks=cfg.max_barracks, barracks_slots_free=0, minerals=cfg.rich_minerals - 1)
    assert planner.barracks_wanted(s) == 0
    s = state(bases=4, barracks=cfg.max_barracks_floating, barracks_slots_free=0, minerals=5000)
    assert planner.barracks_wanted(s) == 0


def test_no_refinery_before_a_barracks(planner: MacroPlanner):
    """Gas with nothing to spend it on delays the first Marines."""
    assert not planner.needs_refinery(opening(minerals=200))
    assert planner.needs_refinery(opening(minerals=200, barracks_pending=1))


def test_second_refinery_comes_with_the_second_base(planner: MacroPlanner):
    assert not planner.needs_refinery(state(bases=1, barracks=3, refineries=1))
    assert not planner.needs_refinery(state(bases=2, barracks=2, refineries=1))
    assert planner.needs_refinery(state(bases=2, barracks=3, refineries=1))


def test_no_more_refineries_while_gas_is_floating(planner: MacroPlanner):
    """The baseline ended games with 800 unspent gas."""
    assert not planner.needs_refinery(state(bases=2, barracks=3, refineries=1, vespene=350))


def test_minerals_piling_up_without_gas_open_another_geyser(planner: MacroPlanner):
    """Four geysers on five bases: 6000 minerals banked and nothing to pair them with."""
    late = dict(bases=5, barracks=10, refineries=4, engineering_bays=2)
    assert planner.needs_refinery(state(minerals=900, vespene=50, **late))
    assert not planner.needs_refinery(state(minerals=300, vespene=50, **late))
    assert not planner.needs_refinery(state(minerals=900, vespene=250, **late))


def test_refineries_are_capped_per_base(planner: MacroPlanner):
    assert not planner.needs_refinery(
        state(bases=1, barracks=3, refineries=2, engineering_bays=1)
    )


# --------------------------------------------------------------------------
# expansion
# --------------------------------------------------------------------------


def test_expands_once_supply_justifies_it(planner: MacroPlanner):
    assert planner.should_expand(opening(supply_used=19, barracks_pending=1))


def test_does_not_expand_too_early(planner: MacroPlanner):
    assert not planner.should_expand(opening(supply_used=14, barracks_pending=1))


def test_does_not_expand_before_a_barracks(planner: MacroPlanner):
    assert not planner.should_expand(opening(supply_used=19))


def test_does_not_queue_a_second_expansion_while_one_is_building(planner: MacroPlanner):
    assert not planner.should_expand(state(bases=1, bases_pending=1, supply_used=40))


def test_takes_a_third_base_on_workers_or_on_the_clock(planner: MacroPlanner):
    assert not planner.should_expand(state(bases=2, workers=30, game_seconds=300.0))
    assert planner.should_expand(state(bases=2, workers=38, game_seconds=300.0))
    assert planner.should_expand(state(bases=2, workers=30, game_seconds=400.0))


def test_later_bases_follow_saturation(planner: MacroPlanner):
    assert planner.should_expand(state(bases=3, workers=54, ideal_workers=54, minerals=100))
    assert not planner.should_expand(state(bases=3, workers=40, ideal_workers=54, minerals=100))


def test_stops_expanding_at_the_base_limit(planner: MacroPlanner):
    cfg = planner.cfg
    assert not planner.should_expand(state(bases=cfg.max_bases, workers=60, ideal_workers=60))


def test_does_not_expand_into_an_attack(planner: MacroPlanner):
    assert not planner.should_expand(
        state(bases=2, workers=40, enemy_in_our_base=True, base_threat_supply=2.0)
    )


# --------------------------------------------------------------------------
# add-ons, tech and upgrades
# --------------------------------------------------------------------------


def test_upgrades_to_orbital_command_once_a_barracks_exists(planner: MacroPlanner):
    s = opening(minerals=200, barracks=1, plain_command_centers_idle=1, supply_depots=1,
                supply_cap=23, supply_left=7, supply_used=16)
    assert Intent.UPGRADE_ORBITAL in planner.plan(s)


def test_does_not_upgrade_orbital_before_a_barracks(planner: MacroPlanner):
    s = opening(minerals=200, barracks=0, plain_command_centers_idle=1)
    assert Intent.UPGRADE_ORBITAL not in planner.plan(s)


def test_first_addon_is_a_reactor(planner: MacroPlanner):
    """Marine count is what holds the first minutes."""
    s = state(bases=1, barracks=1, barracks_reactors=0, barracks_techlabs=0,
              barracks_bare_idle=1, barracks_slots_free=1)
    plan = planner.plan(s)
    assert Intent.BUILD_REACTOR in plan and Intent.BUILD_TECHLAB not in plan


def test_second_addon_is_a_techlab(planner: MacroPlanner):
    s = state(barracks=2, barracks_reactors=1, barracks_techlabs=0,
              barracks_bare_idle=1, barracks_slots_free=1)
    assert Intent.BUILD_TECHLAB in planner.plan(s)


def test_techlabs_stay_a_minority(planner: MacroPlanner):
    assert planner.techlab_target(state(barracks=1)) == 0
    assert planner.techlab_target(state(barracks=3)) == 1
    assert planner.techlab_target(state(barracks=5)) == 2
    assert planner.techlab_target(state(barracks=8)) == 3


def test_a_barracks_getting_an_addon_does_not_also_train(planner: MacroPlanner):
    """One idle Barracks is one order, not an add-on *and* a Marine."""
    s = state(barracks=3, barracks_reactors=2, barracks_techlabs=0,
              barracks_bare_idle=1, barracks_slots_free=1)
    plan = planner.plan(s)
    assert Intent.BUILD_TECHLAB in plan
    assert Intent.TRAIN_MARINE not in plan


def test_a_barracks_trains_when_the_addon_is_unaffordable(planner: MacroPlanner):
    """Idle production waiting on gas is worse than a late add-on."""
    s = state(barracks=3, barracks_reactors=2, barracks_techlabs=0, vespene=0,
              barracks_bare_idle=1, barracks_slots_free=1)
    plan = planner.plan(s)
    assert Intent.BUILD_TECHLAB not in plan
    assert Intent.TRAIN_MARINE in plan


def test_researches_stimpack_first(planner: MacroPlanner):
    s = state(techlabs_idle=1, stimpack_done=False, combat_shield_done=False)
    plan = planner.plan(s)
    assert Intent.RESEARCH_STIMPACK in plan
    assert Intent.RESEARCH_COMBAT_SHIELD not in plan, "one Tech Lab, one research"


def test_two_techlabs_research_in_parallel(planner: MacroPlanner):
    s = state(techlabs_idle=2, stimpack_done=False, combat_shield_done=False)
    plan = planner.plan(s)
    assert Intent.RESEARCH_STIMPACK in plan and Intent.RESEARCH_COMBAT_SHIELD in plan


def test_combat_shield_follows_stimpack(planner: MacroPlanner):
    s = state(techlabs_idle=1, stimpack_pending=True, stimpack_done=False, combat_shield_done=False)
    assert Intent.RESEARCH_COMBAT_SHIELD in planner.plan(s)


def test_concussive_shells_only_with_marauders(planner: MacroPlanner):
    kw = dict(techlabs_idle=1, concussive_done=False)
    assert Intent.RESEARCH_CONCUSSIVE not in planner.plan(state(**kw, marauders=0))
    assert Intent.RESEARCH_CONCUSSIVE in planner.plan(state(**kw, marauders=4))


def test_does_not_re_research_finished_or_running_upgrades(planner: MacroPlanner):
    for kw in (
        dict(),
        dict(stimpack_done=False, stimpack_pending=True,
             combat_shield_done=False, combat_shield_pending=True,
             concussive_done=False, concussive_pending=True),
    ):
        plan = planner.plan(state(techlabs_idle=3, marauders=5, **kw))
        assert Intent.RESEARCH_STIMPACK not in plan
        assert Intent.RESEARCH_COMBAT_SHIELD not in plan
        assert Intent.RESEARCH_CONCUSSIVE not in plan


def test_no_research_without_an_idle_techlab(planner: MacroPlanner):
    plan = planner.plan(state(techlabs_idle=0, stimpack_done=False, combat_shield_done=False))
    assert Intent.RESEARCH_STIMPACK not in plan


def test_engineering_bay_after_stim_on_two_bases(planner: MacroPlanner):
    assert Intent.BUILD_ENGINEERING_BAY in planner.plan(state(game_seconds=300.0))
    assert Intent.BUILD_ENGINEERING_BAY not in planner.plan(state(game_seconds=120.0))
    assert Intent.BUILD_ENGINEERING_BAY not in planner.plan(
        state(game_seconds=300.0, stimpack_done=False)
    )
    assert Intent.BUILD_ENGINEERING_BAY not in planner.plan(
        state(game_seconds=300.0, engineering_bays_pending=1)
    )


def test_second_engineering_bay_on_three_bases(planner: MacroPlanner):
    s = state(bases=3, barracks=8, workers=40, ideal_workers=54, engineering_bays=1,
              game_seconds=500.0)
    assert Intent.BUILD_ENGINEERING_BAY in planner.plan(s)


def test_weapons_before_armor(planner: MacroPlanner):
    plan = planner.plan(state(engineering_bays=1, engineering_bays_idle=1))
    assert Intent.RESEARCH_INFANTRY_WEAPONS in plan
    assert Intent.RESEARCH_INFANTRY_ARMOR not in plan


def test_armor_while_weapons_are_running(planner: MacroPlanner):
    s = state(engineering_bays=2, engineering_bays_idle=1, infantry_weapons_pending=True)
    plan = planner.plan(s)
    assert Intent.RESEARCH_INFANTRY_ARMOR in plan
    assert Intent.RESEARCH_INFANTRY_WEAPONS not in plan


def test_level_two_upgrades_need_an_armory(planner: MacroPlanner):
    kw = dict(engineering_bays=1, engineering_bays_idle=1,
              infantry_weapons_level=1, infantry_armor_level=1, minerals=1000, vespene=1000)
    assert Intent.RESEARCH_INFANTRY_WEAPONS not in planner.plan(state(**kw, armories=0))
    assert Intent.RESEARCH_INFANTRY_WEAPONS in planner.plan(state(**kw, armories=1))


def test_upgrades_stop_at_level_three(planner: MacroPlanner):
    s = state(engineering_bays=2, engineering_bays_idle=2, armories=1,
              infantry_weapons_level=3, infantry_armor_level=3, minerals=2000, vespene=2000)
    plan = planner.plan(s)
    assert Intent.RESEARCH_INFANTRY_WEAPONS not in plan
    assert Intent.RESEARCH_INFANTRY_ARMOR not in plan


def test_upgrade_price_follows_the_level(planner: MacroPlanner):
    """+2 costs 175/175; pricing it as +1 would overspend the budget."""
    kw = dict(engineering_bays=1, engineering_bays_idle=1, armories=1,
              infantry_weapons_level=1, infantry_armor_level=3, minerals=150, vespene=150)
    assert Intent.RESEARCH_INFANTRY_WEAPONS not in planner.plan(state(**kw))
    assert DEFAULT_PRICES["INFANTRYWEAPONS2"] == (175, 175)


def test_factory_then_armory_once_upgrades_start(planner: MacroPlanner):
    # Two Barracks: too few for the Starport to ask for the Factory by itself.
    bare = dict(factories=0, starports=0, medivacs=0, barracks=2, minerals=800)
    assert Intent.BUILD_FACTORY not in planner.plan(state(**bare))
    started = dict(engineering_bays=1, infantry_weapons_pending=True)
    assert Intent.BUILD_FACTORY in planner.plan(state(**started, **bare))
    assert Intent.BUILD_ARMORY not in planner.plan(state(**started, **bare)), "needs the Factory first"
    plan = planner.plan(state(**started, factories=1))
    assert Intent.BUILD_ARMORY in plan and Intent.BUILD_FACTORY not in plan
    assert Intent.BUILD_ARMORY not in planner.plan(state(**started, factories=1, armories_pending=1))


# --------------------------------------------------------------------------
# army composition
# --------------------------------------------------------------------------


def test_one_marine_per_free_production_slot(planner: MacroPlanner):
    assert planner.plan(state(barracks_slots_free=4)).count(Intent.TRAIN_MARINE) == 4


def test_trains_no_army_without_a_free_slot(planner: MacroPlanner):
    plan = planner.plan(state(barracks_slots_free=0))
    assert Intent.TRAIN_MARINE not in plan and Intent.TRAIN_MARAUDER not in plan


def test_mixes_in_marauders_up_to_the_ratio(planner: MacroPlanner):
    kw = dict(barracks_slots_free=1, barracks_techlab_slots_free=1)
    assert Intent.TRAIN_MARAUDER in planner.plan(state(**kw, marines=10, marauders=0))
    assert Intent.TRAIN_MARAUDER not in planner.plan(state(**kw, marines=6, marauders=6))


def test_marauders_only_come_from_techlabs(planner: MacroPlanner):
    plan = planner.plan(state(barracks_slots_free=4, barracks_techlab_slots_free=0,
                              marines=10, marauders=0))
    assert Intent.TRAIN_MARAUDER not in plan
    assert plan.count(Intent.TRAIN_MARINE) == 4


def test_saves_minerals_for_a_marauder_when_gas_is_plentiful(planner: MacroPlanner):
    """Otherwise Marines at 50 minerals always spend the money first and the
    gas piles up unspent -- the baseline ended games with 800+ gas banked."""
    s = state(minerals=80, vespene=300, barracks_slots_free=3, barracks_techlab_slots_free=1,
              marines=10, marauders=0)
    plan = planner.plan(s)
    assert Intent.TRAIN_MARAUDER not in plan, "cannot afford it yet"
    assert Intent.TRAIN_MARINE not in plan, "saving for the Marauder"
    rich = state(minerals=250, vespene=300, barracks_slots_free=3, barracks_techlab_slots_free=1,
                 marines=10, marauders=0)
    plan = planner.plan(rich)
    assert plan.count(Intent.TRAIN_MARAUDER) == 1 and plan.count(Intent.TRAIN_MARINE) == 2


def test_falls_back_to_marines_when_gas_is_short(planner: MacroPlanner):
    """Stalling production on gas is worse than a slightly worse unit mix."""
    plan = planner.plan(state(barracks_slots_free=1, barracks_techlab_slots_free=1,
                              marines=10, marauders=0, vespene=0))
    assert Intent.TRAIN_MARAUDER not in plan
    assert Intent.TRAIN_MARINE in plan


# --------------------------------------------------------------------------
# under attack
# --------------------------------------------------------------------------


def test_defends_when_the_base_is_under_attack(planner: MacroPlanner):
    plan = planner.plan(state(enemy_in_our_base=True, base_threat_supply=3.0, army_supply=40.0))
    assert Intent.DEFEND in plan
    assert Intent.ATTACK not in plan, "defence must pre-empt a push"


def test_a_small_raid_is_not_an_emergency(planner: MacroPlanner):
    """Two Zerglings must not stop the build."""
    s = state(enemy_in_our_base=True, base_threat_supply=1.0, army_supply=20.0)
    assert not planner.is_emergency(s)
    assert Intent.BUILD_ENGINEERING_BAY in planner.plan(state(
        enemy_in_our_base=True, base_threat_supply=1.0, army_supply=20.0, game_seconds=300.0))


def test_a_real_attack_puts_army_first(planner: MacroPlanner):
    s = state(enemy_in_our_base=True, base_threat_supply=20.0, army_supply=10.0,
              minerals=200, barracks_slots_free=3, townhalls_idle=2, workers=20,
              game_seconds=300.0, techlabs_idle=1, stimpack_done=False)
    assert planner.is_emergency(s)
    plan = planner.plan(s)
    assert plan.count(Intent.TRAIN_MARINE) == 3
    assert plan.index(Intent.TRAIN_MARINE) < plan.index(Intent.TRAIN_WORKER)
    for later in (Intent.BUILD_ENGINEERING_BAY, Intent.EXPAND, Intent.RESEARCH_STIMPACK,
                  Intent.BUILD_FACTORY):
        assert later not in plan


def test_an_emergency_still_builds_supply(planner: MacroPlanner):
    """Cutting supply while defending loses the game even if the base holds."""
    s = state(enemy_in_our_base=True, base_threat_supply=20.0, army_supply=10.0,
              supply_used=100, supply_cap=100, supply_left=0)
    assert planner.plan(s)[0] is Intent.BUILD_SUPPLY


def test_a_big_army_shrugs_off_the_same_attack(planner: MacroPlanner):
    assert not planner.is_emergency(
        state(enemy_in_our_base=True, base_threat_supply=20.0, army_supply=60.0)
    )


# --------------------------------------------------------------------------
# stance
# --------------------------------------------------------------------------


def test_attacks_with_a_big_enough_army(planner: MacroPlanner):
    assert planner.plan(state(army_supply=50.0))[-1] is Intent.ATTACK


def test_gathers_instead_of_attacking_with_a_small_army(planner: MacroPlanner):
    assert planner.plan(state(army_supply=6.0))[-1] is Intent.RALLY


def test_does_not_repeat_the_baseline_push_at_22_supply(planner: MacroPlanner):
    """Every baseline loss began with an attack at 22 supply around 5:30."""
    assert planner.plan(state(army_supply=30.0))[-1] is Intent.RALLY


def test_waits_for_stimpack_before_the_first_attack(planner: MacroPlanner):
    s = state(army_supply=60.0, stimpack_done=False, stimpack_pending=True, game_seconds=400.0)
    assert not planner.ready_to_attack(s)


def test_stops_waiting_for_stimpack_eventually(planner: MacroPlanner):
    """A lost tech lab must not keep the army at home for the whole game."""
    s = state(army_supply=60.0, stimpack_done=False, game_seconds=500.0)
    assert planner.ready_to_attack(s)


def test_needs_a_bigger_army_against_a_bigger_enemy(planner: MacroPlanner):
    s = state(army_supply=60.0, enemy_army_supply_known=60.0)
    assert planner.attack_threshold(s) == pytest.approx(78.0)
    assert not planner.ready_to_attack(s)
    assert planner.ready_to_attack(state(army_supply=80.0, enemy_army_supply_known=60.0))


def test_the_attack_threshold_is_capped(planner: MacroPlanner):
    """Otherwise a huge enemy army would mean never leaving the base at all."""
    s = state(enemy_army_supply_known=150.0)
    assert planner.attack_threshold(s) == planner.cfg.attack_army_supply_max


def test_attacks_when_maxed_out_whatever_the_enemy_has(planner: MacroPlanner):
    s = state(army_supply=100.0, enemy_army_supply_known=150.0, supply_used=190, supply_cap=200,
              supply_left=10)
    assert planner.ready_to_attack(s)


def test_an_attack_continues_after_the_first_losses(planner: MacroPlanner):
    """With a single threshold the army turned round when its first Marine died."""
    assert planner.stance(state(army_supply=55.0)) is Intent.ATTACK
    assert planner.stance(state(army_supply=40.0)) is Intent.ATTACK
    assert planner.stance(state(army_supply=23.0)) is Intent.ATTACK


def test_an_attack_is_called_off_after_losing_most_of_the_army(planner: MacroPlanner):
    assert planner.stance(state(army_supply=55.0)) is Intent.ATTACK
    assert planner.stance(state(army_supply=21.0)) is Intent.RALLY, "below 40% of the peak"
    assert planner.attacking is False


def test_reinforcements_raise_the_bar_for_calling_an_attack_off(planner: MacroPlanner):
    assert planner.stance(state(army_supply=55.0)) is Intent.ATTACK
    assert planner.stance(state(army_supply=80.0)) is Intent.ATTACK
    assert planner.stance(state(army_supply=30.0)) is Intent.RALLY, "40% of 80 is 32"


def test_does_not_march_out_again_until_the_army_is_rebuilt(planner: MacroPlanner):
    planner.stance(state(army_supply=55.0))
    planner.stance(state(army_supply=10.0))
    assert planner.stance(state(army_supply=30.0)) is Intent.RALLY
    assert planner.stance(state(army_supply=55.0)) is Intent.RALLY, "the size that failed"
    assert planner.stance(state(army_supply=75.0)) is Intent.ATTACK


def test_a_maxed_out_army_never_retreats(planner: MacroPlanner):
    """At the supply cap nothing more can be built, so falling back gains nothing."""
    planner.stance(state(army_supply=120.0, supply_used=190, supply_cap=200, supply_left=10))
    s = state(army_supply=40.0, supply_used=186, supply_cap=200, supply_left=14)
    assert planner.stance(s) is Intent.ATTACK


def test_defends_when_the_enemy_is_in_the_base(planner: MacroPlanner):
    s = state(army_supply=20.0, enemy_in_our_base=True, base_threat_supply=2.0)
    assert planner.stance(s) is Intent.DEFEND


def test_a_small_raid_does_not_recall_an_attack(planner: MacroPlanner):
    """Two Zerglings in the mineral line must not pull fifty supply home."""
    planner.stance(state(army_supply=55.0))
    s = state(army_supply=55.0, enemy_in_our_base=True, base_threat_supply=2.0)
    assert planner.stance(s) is Intent.ATTACK


def test_a_real_counter_attack_recalls_the_army(planner: MacroPlanner):
    planner.stance(state(army_supply=55.0))
    s = state(army_supply=55.0, enemy_in_our_base=True, base_threat_supply=12.0)
    assert planner.stance(s) is Intent.DEFEND
    assert planner.attacking is False


# --------------------------------------------------------------------------
# scouting and general invariants
# --------------------------------------------------------------------------


def test_scouts_when_the_enemy_base_is_still_unknown(planner: MacroPlanner):
    assert Intent.SCOUT in planner.plan(state(enemy_base_known=False, game_seconds=90.0))


def test_does_not_scout_before_the_configured_time(planner: MacroPlanner):
    assert Intent.SCOUT not in planner.plan(opening(enemy_base_known=False, game_seconds=10.0))


def test_does_not_scout_once_the_enemy_base_is_found(planner: MacroPlanner):
    assert Intent.SCOUT not in planner.plan(state(enemy_base_known=True, game_seconds=600.0))


def test_sends_only_one_scout(planner: MacroPlanner):
    """The baseline re-sent a random worker every step until it saw a building."""
    s = state(enemy_base_known=False, game_seconds=90.0, scout_sent=True)
    assert Intent.SCOUT not in planner.plan(s)


def test_plan_always_ends_with_exactly_one_stance(planner: MacroPlanner):
    """The bot relies on the last entry being the stance."""
    for kw in (
        dict(),
        dict(army_supply=40.0),
        dict(army_supply=1.0),
        dict(enemy_in_our_base=True, base_threat_supply=1.0),
        dict(enemy_in_our_base=True, base_threat_supply=50.0),
        dict(supply_left=0, workers=1, barracks=0),
    ):
        plan = planner.plan(state(**kw))
        assert plan[-1] in STANCES


def test_opening_frame_produces_a_sensible_plan(planner: MacroPlanner):
    plan = planner.plan(opening())
    assert plan == [Intent.TRAIN_WORKER, Intent.RALLY]


def test_the_opening_follows_the_standard_order(planner: MacroPlanner):
    """Depot at 14, Barracks next, then gas -- each as soon as it is affordable."""
    depot = planner.plan(opening(supply_used=14, supply_left=1, minerals=100, townhalls_idle=0))
    assert depot[0] is Intent.BUILD_SUPPLY
    rax = planner.plan(opening(supply_used=16, supply_cap=23, supply_left=7, minerals=150,
                               supply_depots=1, townhalls_idle=0))
    assert rax[0] is Intent.BUILD_BARRACKS
    gas = planner.plan(opening(supply_used=16, supply_cap=23, supply_left=7, minerals=75,
                               supply_depots=1, barracks_pending=1, townhalls_idle=0))
    assert gas[0] is Intent.BUILD_REFINERY


def test_can_afford_reads_the_price_table(planner: MacroPlanner):
    s = state(minerals=100, vespene=0)
    assert planner.can_afford(s, "BARRACKS") is False
    assert planner.can_afford(s, "SUPPLYDEPOT") is True
    assert planner.can_afford(s, "MARAUDER") is False, "needs 25 gas"


def test_every_priced_intent_has_a_price():
    """A missing key would price the intent at zero and overspend silently."""
    from bot.macro.build_order import _PRICE_KEYS

    for intent, key in _PRICE_KEYS.items():
        assert key in DEFAULT_PRICES, f"{intent} -> {key}"


# --------------------------------------------------------------------------
# early attacks: bunker, rush alert, SCVs
# --------------------------------------------------------------------------


def natural_down(**kw) -> MacroState:
    """Two minutes in: Barracks up, the expansion just started."""
    base = dict(game_seconds=125.0, supply_used=20, supply_cap=23, supply_left=3,
                supply_depots=1, barracks=1, barracks_slots_free=0, bases=1, bases_pending=1,
                workers=19, ideal_workers=16, minerals=300)
    base.update(kw)
    return opening(**base)


def test_one_bunker_goes_up_with_the_expansion(planner: MacroPlanner):
    """Started when the attack is seen, a Bunker finishes after the attack."""
    assert Intent.BUILD_BUNKER in planner.plan(natural_down())
    assert planner.bunkers_wanted(natural_down(bunkers=1)) == 0
    assert planner.bunkers_wanted(natural_down(bunkers_pending=1)) == 0


def test_no_bunker_before_the_barracks_or_the_expansion(planner: MacroPlanner):
    assert planner.bunkers_wanted(natural_down(barracks=0)) == 0
    assert planner.bunkers_wanted(natural_down(bases_pending=0)) == 0


def test_a_lost_bunker_is_not_rebuilt_late(planner: MacroPlanner):
    late = natural_down(game_seconds=600.0, bases=3, bases_pending=0, barracks=8)
    assert planner.bunkers_wanted(late) == 0


def test_enemy_army_at_home_early_raises_the_rush_alert(planner: MacroPlanner):
    quiet = natural_down()
    assert not planner.rush_alert(quiet)
    hit = natural_down(game_seconds=150.0, enemy_in_our_base=True, base_threat_supply=3.0,
                       base_threat_melee_supply=3.0)
    assert planner.rush_alert(hit)


def test_the_rush_alert_outlives_the_first_wave(planner: MacroPlanner):
    planner.rush_alert(natural_down(game_seconds=150.0, enemy_in_our_base=True,
                                    base_threat_supply=3.0))
    assert planner.rush_alert(natural_down(game_seconds=260.0))
    assert not planner.rush_alert(natural_down(game_seconds=271.0))


def test_a_big_army_scouted_early_raises_the_alert_but_two_queens_do_not(planner: MacroPlanner):
    assert not planner.rush_alert(natural_down(game_seconds=170.0, enemy_army_supply_known=4.0))
    assert planner.rush_alert(natural_down(game_seconds=170.0, enemy_army_supply_known=12.0))


def test_an_attack_in_the_mid_game_is_not_a_rush(planner: MacroPlanner):
    s = state(game_seconds=400.0, enemy_in_our_base=True, base_threat_supply=20.0,
              enemy_army_supply_known=40.0)
    assert not planner.rush_alert(s)


def test_under_a_rush_alert_production_comes_before_economy(planner: MacroPlanner):
    """Three Barracks at once, a second Bunker, and neither an expansion nor
    add-ons until there is an army to defend them."""
    planner.rush_active = True
    one_base = opening(game_seconds=150.0, supply_used=19, supply_cap=23, supply_left=4,
                       supply_depots=1, barracks=1, barracks_bare_idle=1, minerals=400,
                       army_supply=2.0)
    assert planner.barracks_target(one_base) == 3
    assert not planner.should_expand(one_base)
    assert planner.bunkers_wanted(one_base) == 1
    assert planner.bunkers_wanted(natural_down(bunkers=1)) == 1
    assert planner.bunkers_wanted(natural_down(bunkers=2)) == 0

    plan = planner.plan(
        opening(game_seconds=150.0, supply_used=19, supply_cap=23, supply_left=4,
                supply_depots=1, barracks=1, barracks_bare_idle=1, barracks_slots_free=1,
                minerals=600, vespene=100, army_supply=2.0, enemy_in_our_base=True,
                base_threat_supply=2.0, base_threat_melee_supply=2.0)
    )
    assert Intent.BUILD_REACTOR not in plan and Intent.BUILD_TECHLAB not in plan
    assert Intent.EXPAND not in plan
    assert Intent.TRAIN_MARINE in plan


def test_the_alert_stops_holding_the_build_back_once_there_is_an_army(planner: MacroPlanner):
    planner.rush_active = True
    s = opening(game_seconds=200.0, supply_used=40, supply_cap=46, supply_left=6,
                supply_depots=4, barracks=3, minerals=400, army_supply=18.0)
    assert planner.should_expand(s)


def test_scvs_fight_only_the_part_of_an_early_attack_the_army_cannot(planner: MacroPlanner):
    raid = dict(game_seconds=170.0, enemy_in_our_base=True, workers=20)
    none = planner.militia_wanted(opening(**raid, base_threat_supply=4.0,
                                          base_threat_melee_supply=4.0, army_supply=6.0))
    some = planner.militia_wanted(opening(**raid, base_threat_supply=6.0,
                                          base_threat_melee_supply=6.0, army_supply=3.0))
    assert none == 0
    assert some == 6


def test_scvs_are_not_all_pulled(planner: MacroPlanner):
    raid = dict(game_seconds=170.0, enemy_in_our_base=True, base_threat_supply=20.0,
                base_threat_melee_supply=20.0, army_supply=0.0)
    assert planner.militia_wanted(opening(**raid, workers=30)) == 12
    assert planner.militia_wanted(opening(**raid, workers=10)) == 4
    assert planner.militia_wanted(opening(**raid, workers=5)) == 0


def test_scvs_do_not_chase_what_they_cannot_catch_or_fight_late(planner: MacroPlanner):
    """Reapers, Marines, air: the executor reports no melee threat for those."""
    air = opening(game_seconds=170.0, enemy_in_our_base=True, workers=20,
                  base_threat_supply=6.0, base_threat_melee_supply=0.0)
    late = state(game_seconds=400.0, enemy_in_our_base=True, workers=40,
                 base_threat_supply=30.0, base_threat_melee_supply=30.0, army_supply=4.0)
    assert planner.militia_wanted(air) == 0
    assert planner.militia_wanted(late) == 0


def test_the_plan_asks_for_one_militia_intent_per_scv_and_still_ends_with_a_stance(
    planner: MacroPlanner,
):
    s = opening(game_seconds=170.0, enemy_in_our_base=True, workers=20, supply_depots=1,
                base_threat_supply=6.0, base_threat_melee_supply=6.0, army_supply=3.0)
    plan = planner.plan(s)
    assert plan.count(Intent.MILITIA) == 6
    assert plan[-1] in STANCES
    quiet = planner.plan(opening(game_seconds=200.0, workers=20, supply_depots=1))
    assert Intent.MILITIA not in quiet


def ready(**kw) -> MacroState:
    return state(**{**dict(army_supply=60.0, game_seconds=490.0, enemy_army_unseen_seconds=200.0), **kw})


def test_looks_at_the_enemy_army_before_setting_out(planner: MacroPlanner):
    """Six games against Protoss were lost by attacking an army of 1.6 times
    the value or more, with nothing known of it."""
    plan = planner.plan(ready(orbital_energy_charges=1))
    assert Intent.SCAN_ARMY in plan and Intent.CALL_MULE not in plan
    assert plan[-1] is Intent.RALLY
    seen = dict(enemy_army_unseen_seconds=2.0, game_seconds=492.0)
    assert planner.plan(ready(**seen, enemy_army_supply_known=70.0))[-1] is Intent.RALLY
    assert planner.plan(ready(**seen, enemy_army_supply_known=30.0))[-1] is Intent.ATTACK


def test_does_not_wait_for_ever_for_a_look(planner: MacroPlanner):
    assert planner.plan(ready())[-1] is Intent.RALLY
    assert planner.plan(ready(game_seconds=520.0))[-1] is Intent.RALLY
    assert planner.plan(ready(game_seconds=536.0))[-1] is Intent.ATTACK


def test_attacks_after_two_looks_that_found_nothing(planner: MacroPlanner):
    assert Intent.SCAN_ARMY in planner.plan(ready(orbital_energy_charges=2))
    second = planner.plan(ready(orbital_energy_charges=1, game_seconds=500.0))
    assert Intent.SCAN_ARMY in second and second[-1] is Intent.RALLY  # not before it shows
    assert planner.plan(ready(game_seconds=504.0))[-1] is Intent.ATTACK


def test_keeps_the_energy_for_a_scan_that_is_due_soon(planner: MacroPlanner):
    unseen = dict(enemy_army_unseen_seconds=200.0, orbital_energy_charges=1)
    assert planner.mules_wanted(state(**unseen, game_seconds=200.0)) == 1
    assert planner.mules_wanted(state(**unseen, game_seconds=300.0)) == 0
    assert planner.mules_wanted(state(orbital_energy_charges=1, game_seconds=300.0)) == 1


def test_vikings_are_started_on_the_tech_alone(planner: MacroPlanner):
    assert planner.viking_target(state()) == 0
    assert planner.viking_target(state(enemy_viking_tech=True)) == planner.cfg.vikings_on_tech
    plan = planner.plan(state(enemy_viking_tech=True, starports_idle=1))
    assert Intent.TRAIN_VIKING in plan


# --------------------------------------------------------------------------
# detection: scans and turrets
# --------------------------------------------------------------------------


def test_scans_when_something_hidden_is_hurting_us(planner: MacroPlanner):
    s = state(hidden_threat=True, cloak_tech_seen=True, orbital_energy_charges=1)
    plan = planner.plan(s)
    assert plan.count(Intent.SCAN) == 1
    assert Intent.CALL_MULE not in plan
    assert Intent.SCAN not in planner.plan(state(orbital_energy_charges=2))


def test_does_not_stack_scans(planner: MacroPlanner):
    """A scan lasts twelve seconds; a second one a step later buys nothing."""
    first = state(hidden_threat=True, cloak_tech_seen=True, orbital_energy_charges=3,
                  game_seconds=400.0)
    assert Intent.SCAN in planner.plan(first)
    again = state(hidden_threat=True, cloak_tech_seen=True, orbital_energy_charges=2,
                  game_seconds=403.0)
    assert Intent.SCAN not in planner.plan(again)
    later = state(hidden_threat=True, cloak_tech_seen=True, orbital_energy_charges=2,
                  game_seconds=410.0)
    assert Intent.SCAN in planner.plan(later)


def test_cannot_scan_without_energy(planner: MacroPlanner):
    s = state(hidden_threat=True, cloak_tech_seen=True, orbital_energy_charges=0)
    assert Intent.SCAN not in planner.plan(s)
    # ...and asking again when the energy arrives is not blocked by a cooldown
    # that never started.
    assert Intent.SCAN in planner.plan(
        state(hidden_threat=True, cloak_tech_seen=True, orbital_energy_charges=1, game_seconds=201.0)
    )


def test_all_energy_goes_to_mules_until_cloak_is_seen(planner: MacroPlanner):
    assert planner.mules_wanted(state(orbital_energy_charges=3)) == 3
    assert planner.mules_wanted(state(orbital_energy_charges=3, cloak_tech_seen=True)) == 2
    assert planner.mules_wanted(state(orbital_energy_charges=1, cloak_tech_seen=True)) == 0
    assert planner.mules_wanted(state(orbital_energy_charges=3, cloak_tech_seen=True), 1) == 1


def test_an_emergency_still_scans(planner: MacroPlanner):
    s = state(hidden_threat=True, cloak_tech_seen=True, orbital_energy_charges=1,
              enemy_in_our_base=True, base_threat_supply=30.0, army_supply=4.0)
    assert planner.is_emergency(s)
    assert Intent.SCAN in planner.plan(s)


def test_turrets_in_every_mineral_line_once_cloak_is_seen(planner: MacroPlanner):
    quiet = state(engineering_bays=1)
    assert planner.turrets_wanted(quiet) == 0
    seen = dict(cloak_tech_seen=True, engineering_bays=1, bases=3)
    assert planner.turrets_wanted(state(**seen)) == 1
    assert planner.turrets_wanted(state(**seen, missile_turrets=2)) == 1
    assert planner.turrets_wanted(state(**seen, missile_turrets=3)) == 0
    assert planner.turrets_wanted(state(**seen, missile_turrets_pending=1)) == 0
    assert Intent.BUILD_MISSILE_TURRET in planner.plan(state(**seen, minerals=1000))


def test_cloak_brings_the_engineering_bay_forward(planner: MacroPlanner):
    """Turrets need it, and it is otherwise not built before four minutes."""
    early = dict(game_seconds=150.0, engineering_bays=0, stimpack_done=False)
    assert Intent.BUILD_ENGINEERING_BAY not in planner.plan(state(**early))
    assert planner.turrets_wanted(state(**early, cloak_tech_seen=True)) == 0
    assert Intent.BUILD_ENGINEERING_BAY in planner.plan(state(**early, cloak_tech_seen=True))


# --------------------------------------------------------------------------
# medivacs
# --------------------------------------------------------------------------


def bio(**kw) -> MacroState:
    """Two bases, three Barracks, Stimpack on the way: time for air support."""
    base = dict(minerals=600, vespene=300, stimpack_done=False, stimpack_pending=True,
                game_seconds=260.0, factories=0, starports=0, medivacs=0)
    base.update(kw)
    return state(**base)


def test_factory_then_starport_once_the_infantry_core_exists(planner: MacroPlanner):
    assert Intent.BUILD_FACTORY in planner.plan(bio())
    with_factory = planner.plan(bio(factories=1))
    assert Intent.BUILD_STARPORT in with_factory and Intent.BUILD_FACTORY not in with_factory
    assert Intent.BUILD_STARPORT not in planner.plan(bio(factories=1, starports_pending=1))
    assert Intent.BUILD_STARPORT not in planner.plan(bio(factories=1, starports=1))


def test_no_starport_before_stim_three_barracks_and_a_second_base(planner: MacroPlanner):
    for kw in (dict(stimpack_pending=False), dict(barracks=2), dict(bases=1)):
        plan = planner.plan(bio(factories=1, **kw))
        assert Intent.BUILD_STARPORT not in plan, kw


def test_medivac_count_follows_the_army_between_two_limits(planner: MacroPlanner):
    port = dict(factories=1, starports=1, starports_idle=1)
    assert planner.medivac_target(bio(starports=0, army_supply=80.0)) == 0
    assert planner.medivac_target(bio(**port, army_supply=6.0)) == 2
    assert planner.medivac_target(bio(**port, army_supply=48.0)) == 4
    assert planner.medivac_target(bio(**port, army_supply=150.0)) == 6


def test_trains_medivacs_only_up_to_the_target_and_only_from_idle_starports(planner: MacroPlanner):
    port = dict(factories=1, starports=1, army_supply=30.0)
    assert planner.plan(bio(**port, starports_idle=1, medivacs=0)).count(Intent.TRAIN_MEDIVAC) == 1
    assert Intent.TRAIN_MEDIVAC not in planner.plan(bio(**port, starports_idle=0, medivacs=0))
    assert Intent.TRAIN_MEDIVAC not in planner.plan(bio(**port, starports_idle=1, medivacs=2))


def test_no_medivacs_in_an_emergency(planner: MacroPlanner):
    s = bio(factories=1, starports=1, starports_idle=1, army_supply=4.0,
            enemy_in_our_base=True, base_threat_supply=30.0)
    assert planner.is_emergency(s)
    assert Intent.TRAIN_MEDIVAC not in planner.plan(s)


def test_replaces_a_base_that_is_mined_out(planner: MacroPlanner):
    full = planner.cfg.max_bases
    assert planner.should_expand(state(bases=full, bases_mined_out=1, workers=60, ideal_workers=60))
    assert not planner.should_expand(
        state(bases=full + 1, bases_mined_out=1, workers=60, ideal_workers=60)
    )


def test_a_small_raid_does_not_turn_a_big_attack_round():
    raid = dict(enemy_in_our_base=True, base_threat_supply=9.0, army_supply=100.0)
    for share, wanted in ((0.0, Intent.DEFEND), (0.25, Intent.ATTACK)):
        planner = MacroPlanner(MacroConfig(recall_share=share))
        planner.attacking = True
        assert planner.stance(state(**raid)) is wanted
        assert planner.stance(state(**{**raid, "base_threat_supply": 30.0})) is Intent.DEFEND
