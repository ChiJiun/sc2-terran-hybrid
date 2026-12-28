"""The toolbox offers what the game allows, and nothing else."""

import random

import pytest

from bot.macro.build_order import STANCES, Intent, MacroConfig, MacroPlanner, MacroState
from bot.macro.tools import TOOLS, Toolbox

I = Intent
RICH = dict(minerals=5000, vespene=5000, supply_left=50, workers=30, bases=2)


def test_every_decision_is_a_tool_or_a_stance():
    assert set(TOOLS) | STANCES == set(Intent) and not set(TOOLS) & STANCES
    assert len(Toolbox(MacroState()).usable()) == len(TOOLS)


@pytest.mark.parametrize("tool, missing, there", [
    (I.BUILD_BARRACKS, {}, {"supply_depots": 1}),
    (I.BUILD_FACTORY, {"supply_depots": 1}, {"barracks": 1}),
    (I.BUILD_STARPORT, {"barracks": 1}, {"factories": 1}),
    (I.BUILD_MISSILE_TURRET, {}, {"engineering_bays": 1}),
    (I.BUILD_REFINERY, {"refineries": 4}, {"refineries": 3}),
    (I.UPGRADE_ORBITAL, {"plain_command_centers_idle": 1, "townhalls_idle": 1},
     {"plain_command_centers_idle": 1, "townhalls_idle": 1, "barracks": 1}),
    (I.RESEARCH_STIMPACK, {"techlabs_idle": 1, "stimpack_pending": True}, {"techlabs_idle": 1}),
    (I.RESEARCH_INFANTRY_ARMOR, {"engineering_bays_idle": 1, "infantry_armor_level": 1},
     {"engineering_bays_idle": 1, "infantry_armor_level": 1, "armories": 1}),
    (I.TRAIN_THOR, {"factory_techlab_slots_free": 1}, {"factory_techlab_slots_free": 1, "armories": 1}),
    (I.SCAN, {}, {"orbital_energy_charges": 1}),
    (I.SCOUT, {"scout_sent": True}, {}),
])
def test_what_a_tool_needs(tool, missing, there):
    assert not Toolbox(MacroState(**{**RICH, **missing})).can(tool)
    assert Toolbox(MacroState(**{**RICH, **there})).can(tool)


def test_money_and_supply_run_out():
    s = dict(barracks=3, barracks_slots_free=3, bases=1)
    box = Toolbox(MacroState(minerals=120, supply_left=5, **s))
    box.use(I.TRAIN_MARINE)
    box.use(I.TRAIN_MARINE)
    assert not box.can(I.TRAIN_MARINE)
    assert not Toolbox(MacroState(minerals=500, supply_left=0, **s)).can(I.TRAIN_MARINE)
    with pytest.raises(ValueError):
        box.use(I.TRAIN_MARINE)


def test_a_building_does_one_thing_at_a_time():
    box = Toolbox(MacroState(**RICH, barracks=1, barracks_slots_free=1, barracks_bare_idle=1))
    box.use(I.TRAIN_MARINE)
    assert not box.can(I.BUILD_REACTOR)
    box = Toolbox(MacroState(**RICH, barracks=1, plain_command_centers_idle=1, townhalls_idle=1))
    box.use(I.UPGRADE_ORBITAL)
    assert not box.can(I.TRAIN_WORKER)
    box = Toolbox(MacroState(**RICH, factories=2, factories_bare_idle=1, factory_reactor_slots_free=1))
    box.use(I.BUILD_FACTORY_TECHLAB)
    box.use(I.TRAIN_HELLION)
    assert not box.can(I.TRAIN_HELLION)


def _some_state(rng: random.Random) -> MacroState:
    n = lambda top: rng.randint(0, top)
    s = dict(
        minerals=n(1500), vespene=n(800), supply_left=100, supply_used=n(190), supply_cap=200, workers=5 + n(60),
        bases=1 + n(3), bases_pending=n(1), supply_depots=1 + n(9), refineries=n(4), ideal_workers=16 + n(50),
        barracks=1 + n(6), factories=n(3), engineering_bays=n(2), armories=n(2),
        orbital_energy_charges=n(3), techlabs_idle=n(2), infantry_weapons_level=n(3), infantry_armor_level=n(3),
        vehicle_weapons_level=n(3), vehicle_armor_level=n(3), stimpack_done=bool(n(1)), tanks=n(8), marauders=n(9),
        game_seconds=float(n(900)), enemy_in_our_base=not n(4), base_threat_supply=float(n(20)),
        base_threat_melee_supply=float(n(10)), cloak_tech_seen=not n(3), enemy_viking_tech=not n(3), army_supply=float(n(90)),
    )
    s["townhalls_idle"] = n(s["bases"])
    s["plain_command_centers_idle"] = n(s["townhalls_idle"])
    s["barracks_bare_idle"], s["barracks_techlab_slots_free"] = n(s["barracks"] // 2), n(s["barracks"] // 2)
    s["barracks_slots_free"] = s["barracks_bare_idle"] + s["barracks_techlab_slots_free"] + n(2)
    s["factories_bare_idle"], s["factory_techlab_slots_free"] = n(s["factories"]), n(s["factories"])
    s["factory_reactor_slots_free"] = n(2)
    s["starports"] = n(2) if s["factories"] else 0
    s["starports_bare_idle"] = s["starports_idle"] = n(s["starports"])
    s["engineering_bays_idle"], s["armories_idle"] = n(s["engineering_bays"]), n(s["armories"])
    return MacroState(**s)


@pytest.mark.parametrize("army", ["", "max_tanks=8", "max_tanks=8,repairs=1"])
def test_all_the_rules_ever_ask_for_is_in_the_box(army):
    """The rules know the game. What they order and the box refuses is either
    a mistake in the box or an order that never did anything."""
    rng = random.Random(3)
    refused = set()
    for _ in range(3000):
        s = _some_state(rng)
        planner = MacroPlanner(MacroConfig(), army)
        box = Toolbox(s)
        for intent in planner.plan(s):
            if intent in STANCES:
                continue
            if box.can(intent):
                box.use(intent)
            else:
                refused.add(intent)
    assert not refused
