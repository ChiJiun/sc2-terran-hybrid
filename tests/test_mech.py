"""Factory units: what to build, and when a Siege Tank digs in."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from bot.macro.build_order import (
    OPENINGS,
    Intent,
    MacroPlanner,
    MacroState,
    choose_opening,
)
from bot.macro.scouting import Composition, composition
from bot.tactics.siege import Dig, SiegeControl


def planner(name: str) -> MacroPlanner:
    return MacroPlanner(replace(OPENINGS[name]))


def state(**kw) -> MacroState:
    base = dict(
        minerals=2000, vespene=2000, supply_used=80, supply_cap=140, supply_left=60,
        workers=40, ideal_workers=44, bases=2, supply_depots=10, refineries=4, bunkers=1,
        barracks=3, barracks_reactors=2, barracks_techlabs=1, marines=16, army_supply=16.0,
        stimpack_done=True, combat_shield_done=True, game_seconds=360.0, enemy_base_known=True,
    )
    base.update(kw)
    return MacroState(**base)


def test_the_standard_game_makes_no_vehicles():
    s = state(factories=1, factories_bare_idle=1, factory_techlab_slots_free=1,
              factory_reactor_slots_free=1, armories_idle=1)
    vehicle = {Intent.TRAIN_TANK, Intent.TRAIN_HELLION, Intent.TRAIN_THOR,
               Intent.BUILD_FACTORY_TECHLAB, Intent.BUILD_FACTORY_REACTOR,
               Intent.RESEARCH_VEHICLE_WEAPONS}
    assert not vehicle & set(planner("standard").plan(s))


def test_tanks_join_the_infantry():
    p = planner("tanks")
    assert Intent.BUILD_FACTORY in p.plan(state())
    assert Intent.BUILD_FACTORY_TECHLAB in p.plan(state(factories=1, factories_bare_idle=1))
    plan = p.plan(state(factories=1, factory_techlabs=1, factory_techlab_slots_free=1,
                        barracks_slots_free=2))
    assert Intent.TRAIN_TANK in plan and Intent.TRAIN_MARINE in plan
    assert Intent.TRAIN_THOR not in plan


def test_no_more_tanks_than_wanted_or_against_an_air_force():
    ready = dict(factories=1, factory_techlabs=1, factory_techlab_slots_free=1)
    assert Intent.TRAIN_TANK not in planner("tanks").plan(state(**ready, tanks=8))
    air = Composition(air=20.0, other=4.0)
    assert Intent.TRAIN_TANK not in planner("tanks").plan(state(**ready, enemy_composition=air))
    mech = planner("mech").plan(state(**ready, armories=1, enemy_composition=air))
    assert Intent.TRAIN_THOR in mech


def test_mech_builds_factories_instead_of_barracks():
    p = planner("mech")
    s = state(barracks=2, barracks_reactors=2, barracks_techlabs=0, minerals=5000)
    plan = p.plan(s)
    assert Intent.BUILD_BARRACKS not in plan and Intent.BUILD_FACTORY in plan
    assert p.factory_target(state(workers=20)) == 1
    assert p.factory_target(state(bases=3, workers=60)) == 6
    assert p.factory_target(state(bases=1)) == 0


def test_every_third_factory_of_a_mech_army_makes_hellions():
    p = planner("mech")
    first = p.plan(state(factories=1, factories_bare_idle=1))
    third = p.plan(state(factories=3, factory_techlabs=2, factories_bare_idle=1))
    assert Intent.BUILD_FACTORY_TECHLAB in first and Intent.BUILD_FACTORY_REACTOR in third
    made = p.plan(state(factories=3, factory_reactors=1, factory_reactor_slots_free=2, hellions=13))
    assert made.count(Intent.TRAIN_HELLION) == 1  # up to the limit of 14


def test_gas_follows_the_workers():
    mech, tanks = planner("mech"), planner("tanks")
    s = lambda workers, refineries: state(factories=1, workers=workers, refineries=refineries, minerals=300, vespene=50)
    assert mech.needs_refinery(s(20, 1)) and not mech.needs_refinery(s(24, 2))
    assert mech.needs_refinery(s(30, 2)) and not mech.needs_refinery(s(30, 3))
    assert mech.needs_refinery(s(36, 3)) and not tanks.needs_refinery(s(36, 3))


def test_mech_upgrades_vehicles():
    plan = planner("mech").plan(state(factories=2, armories=1, armories_idle=1))
    assert Intent.RESEARCH_VEHICLE_WEAPONS in plan
    assert Intent.RESEARCH_VEHICLE_ARMOR not in plan  # one Armory, one at a time


def test_vehicles_do_not_ask_for_medivacs():
    p = planner("tanks")
    s = state(starports=1, army_supply=16.0 + 24.0, tanks=8)
    assert p.medivac_target(s) == p.medivac_target(state(starports=1))


# --------------------------------------------------------------------------


def dig(control, x, *, sieged=False, enemies=(), supply=2.0, holding=False, now=0.0):
    enemy_xy = np.array([(e, 0.0) for e in enemies], dtype=float).reshape(-1, 2)
    return control.update([1], np.array([(x, 0.0)]), [sieged], enemy_xy,
                          np.full(len(enemy_xy), supply), [holding], now)[0]


def test_a_tank_digs_in_for_a_real_target_only():
    c = SiegeControl()
    assert dig(c, 0.0) is Dig.KEEP
    assert dig(c, 0.0, enemies=(12.0,)) is Dig.KEEP  # one unit of two supply
    assert dig(c, 0.0, enemies=(12.0, 12.5)) is Dig.IN
    assert dig(c, 0.0, enemies=(14.0, 14.5)) is Dig.KEEP
    assert dig(c, 0.0, enemies=(1.0, 12.0)) is Dig.KEEP  # already on top of it


def test_a_tank_at_its_post_digs_in_without_an_enemy():
    c = SiegeControl()
    assert dig(c, 0.0, holding=True) is Dig.IN
    assert dig(c, 0.0, sieged=True, holding=True, now=100.0) is Dig.KEEP
    assert dig(c, 0.0, sieged=True, now=101.0) is Dig.KEEP
    assert dig(c, 0.0, sieged=True, now=104.0) is Dig.OUT


def test_a_dug_in_tank_waits_for_the_enemy_to_be_gone():
    c = SiegeControl(linger=3.0)
    assert dig(c, 0.0, sieged=True, enemies=(15.0,), now=0.0) is Dig.KEEP
    assert dig(c, 0.0, sieged=True, now=2.0) is Dig.KEEP
    assert dig(c, 0.0, sieged=True, enemies=(10.0,), now=2.5) is Dig.KEEP
    assert dig(c, 0.0, sieged=True, now=5.0) is Dig.KEEP
    assert dig(c, 0.0, sieged=True, enemies=(1.0,), now=6.0) is Dig.OUT  # cannot hit it


def test_money_that_piles_up_buys_more_factories():
    p = planner("mech")
    s = state(bases=4, workers=66, factories=6, factory_techlabs=4, factory_reactors=2)
    assert p.factory_target(s) == 7
    assert p.factory_target(replace(s, factory_techlab_slots_free=1)) == 6
    assert p.factory_target(replace(s, factories_pending=1)) == 6
    assert p.factory_target(replace(s, minerals=300)) == 6
    assert p.factory_target(replace(s, factories=10)) == 10


def test_auto_plays_mech_against_terran_and_the_standard_game_otherwise():
    assert choose_opening("auto", "Terran") == "mech"
    for race in ("Protoss", "Zerg", "Random"):
        assert choose_opening("auto", race) == "standard"


def test_infantry_adds_tanks_once_money_piles_up():
    late = dict(game_seconds=700.0, minerals=1500, vespene=600)
    p = MacroPlanner(replace(OPENINGS["standard"]))
    p.plan(state(game_seconds=700.0, minerals=500, vespene=600))
    p.plan(state(**{**late, "game_seconds": 300.0}))
    p.plan(state(**late, enemy_composition=Composition(air=30.0)))
    assert p.cfg.max_tanks == 0
    p.plan(state(**late))
    assert p.cfg.max_tanks == p.cfg.late_tanks and not p.is_mech
    p.plan(state(game_seconds=720.0, minerals=0))
    assert p.cfg.max_tanks == p.cfg.late_tanks


def test_mech_goes_back_to_infantry_against_an_air_force():
    p = MacroPlanner(replace(OPENINGS["mech"]))
    p.plan(state(game_seconds=700.0, enemy_composition=Composition(armored=30.0, air=20.0)))
    p.plan(state(game_seconds=300.0, enemy_composition=Composition(air=30.0)))
    assert p.is_mech
    p.plan(state(game_seconds=700.0, enemy_composition=Composition(armored=10.0, air=30.0)))
    assert p.cfg == OPENINGS["standard"]


def test_a_named_way_to_play_is_kept_whatever_the_enemy_is():
    assert choose_opening("standard", "Terran") == "standard"
    assert choose_opening("tanks", "Zerg") == "tanks"
    assert choose_opening("no-such-plan", "Terran") == "standard"


def test_an_attack_that_only_loses_units_is_called_off_although_it_is_reinforced():
    # Two lost games against people: Marines walked into Siege Tanks for twelve
    # minutes, and new ones kept the army too big to be judged beaten.
    p = planner("standard")
    fight = dict(army_supply=60.0, game_seconds=600.0)
    assert p.stance(state(**fight)) is Intent.ATTACK
    assert p.stance(state(**fight, army_value_lost=1900.0)) is Intent.ATTACK
    assert p.stance(state(**fight, army_value_lost=2400.0, value_killed=400.0)) is Intent.RALLY
    assert p.stance(state(**fight, army_value_lost=2400.0, value_killed=400.0)) is Intent.RALLY
    bigger = dict(fight, army_supply=80.0, army_value_lost=2400.0, value_killed=400.0)
    assert p.stance(state(**bigger)) is Intent.ATTACK


def test_an_even_trade_is_kept_up_until_it_turns():
    p = planner("standard")
    fight = dict(army_supply=60.0, game_seconds=600.0)
    p.stance(state(**fight))
    assert p.stance(state(**fight, army_value_lost=2100.0, value_killed=2000.0)) is Intent.ATTACK
    # Judged from there on: the first exchange does not pay for the second.
    assert p.stance(state(**fight, army_value_lost=4200.0, value_killed=2500.0)) is Intent.RALLY


def test_vikings_are_made_for_carriers_and_not_for_mutalisks():
    p = planner("standard")
    port = dict(factories=1, starports=1, starports_idle=1, medivacs=2, minerals=3000)
    carriers = composition({"CARRIER": 18.0, "ZEALOT": 10.0})
    plan = p.plan(state(**port, enemy_composition=carriers))
    assert Intent.TRAIN_VIKING in plan and Intent.BUILD_STARPORT in plan
    plan = p.plan(state(**port, enemy_composition=composition({"MUTALISK": 20.0})))
    assert Intent.TRAIN_VIKING not in plan and Intent.BUILD_STARPORT not in plan


def test_a_big_bank_buys_more_barracks_than_the_usual_limit():
    p = planner("standard")
    busy = dict(bases=4, barracks=p.cfg.max_barracks, barracks_slots_free=0)
    assert p.barracks_target(state(**{**busy, "minerals": 900})) == p.cfg.max_barracks
    assert p.barracks_target(state(**{**busy, "minerals": 2500})) == p.cfg.max_barracks + 1


def test_mech_with_air_builds_vikings_nobody_asked_for_once_it_has_two_factories():
    p = MacroPlanner(replace(OPENINGS["mech_air"]))
    assert p.is_mech
    assert p.viking_target(state(factories=1)) == 0
    assert p.viking_target(state(factories=2)) == p.cfg.min_vikings > 0
    assert MacroPlanner(replace(OPENINGS["mech"])).viking_target(state(factories=2)) == 0


def test_greedy_takes_the_third_base_earlier_and_never_the_second():
    greedy, standard = (MacroPlanner(replace(OPENINGS[n])) for n in ("greedy", "standard"))
    early = state(bases=2, barracks=2, workers=30, game_seconds=200.0)
    assert greedy.should_expand(early) and not standard.should_expand(early)
    assert greedy.cfg.expand_at_supply == standard.cfg.expand_at_supply


def test_settings_can_be_changed_by_name_to_compare_ways_to_play():
    from bot.macro.build_order import MacroConfig, with_changes

    cfg = with_changes(MacroConfig(), "repairs=1, repair_crew=3")
    assert cfg.repairs is True and cfg.repair_crew == 3
    assert with_changes(MacroConfig(), "") == MacroConfig()


def test_research_orders_are_the_ones_the_game_accepts():
    """The game's data names a campaign ability for vehicle armour, and the
    order was ignored in every game."""
    pytest.importorskip("sc2")
    from bot.macro import executor as e

    for upgrade in (*e._WEAPONS, *e._ARMOR, *e._VEHICLE_WEAPONS, *e._VEHICLE_ARMOR):
        assert "SWARM" not in e.RESEARCH_ABILITY[upgrade].name
    assert e.RESEARCH_ABILITY[e._VEHICLE_ARMOR[0]].value == 864


def air_plan(p, **kw):
    counted = []
    have = dict(factories=1, starports=1, starports_idle=1, minerals=3000, vespene=3000, marines=40, army_supply=40.0)
    p._plan_starports(state(**{**have, **kw}), lambda i, **_: counted.append(i) or True)
    return counted


def test_a_fleet_does_not_keep_every_medivac_from_being_built():
    fleet = composition({"CARRIER": 30.0})
    usual = MacroPlanner(replace(OPENINGS["standard"], air_response=False))
    old = air_plan(usual, starports_idle=4, vikings=4, enemy_composition=fleet)
    assert Intent.TRAIN_MEDIVAC not in old
    p = MacroPlanner(replace(OPENINGS["standard"]))
    plan = air_plan(p, starports_idle=4, vikings=4, enemy_composition=fleet)
    assert plan.count(Intent.TRAIN_MEDIVAC) == 2 and plan.count(Intent.TRAIN_VIKING) == 2


def test_starports_get_reactors_before_the_fleet_is_there_but_not_under_it():
    p = MacroPlanner(replace(OPENINGS["standard"], air_response=True))
    ahead = dict(enemy_viking_tech=True, starports_bare_idle=1)
    assert air_plan(p, **ahead) == [Intent.BUILD_STARPORT_REACTOR]
    assert Intent.BUILD_STARPORT_REACTOR not in air_plan(p, **ahead, starport_reactors_pending=1)
    now = air_plan(p, **ahead, enemy_composition=composition({"CARRIER": 12.0}))
    assert now == [Intent.TRAIN_VIKING]


def test_the_tech_alone_brings_a_second_starport():
    have = dict(factories=1, starports=1, minerals=3000, vespene=3000, enemy_viking_tech=True)
    quick = MacroPlanner(replace(OPENINGS["standard"]))
    assert Intent.BUILD_STARPORT in quick.plan(state(**have))
    usual = MacroPlanner(replace(OPENINGS["standard"], air_response=False))
    assert Intent.BUILD_STARPORT not in usual.plan(state(**have))
