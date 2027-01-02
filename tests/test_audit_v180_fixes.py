"""Regression tests for the 19 bugs found in the pre-v1.8.0 deep codebase audit."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bot.macro.backfill import backfill_strategy_features
from bot.macro.build_order import Intent, MacroPlanner, MacroState, OPENINGS, Orders
from bot.macro.strategy import FEATURES
from bot.macro.tool_policy import MacroToolNet
from bot.micro import craft
from bot.tactics.army import Sweep
from bot.tactics.dodge import escape
from bot.tactics.drop import DropPlan, FLY_SECONDS, Phase


def _unit(name: str, x: float, y: float, *, tag: int = 1, flying: bool = False,
          hp: float = 100.0, hp_max: float = 100.0, shield: float = 0.0,
          radius: float = 0.5, cooldown: float = 0.0, can_attack_air: bool = True):
    return SimpleNamespace(
        name=name,
        type_id=SimpleNamespace(name=name),
        position=SimpleNamespace(x=x, y=y, __iter__=lambda self: iter((self.x, self.y)),
                                 distance_to=lambda other: ((x - other.x) ** 2 + (y - other.y) ** 2) ** 0.5),
        tag=tag,
        is_flying=flying,
        health=hp,
        health_max=hp_max,
        shield=shield,
        shield_max=shield,
        radius=radius,
        weapon_cooldown=cooldown,
        order_target=None,
        air_range=0.0,
        can_attack_air=can_attack_air,
    )


def test_vikings_can_target_colossus_in_craft():
    viking = craft.CRAFT["VIKINGFIGHTER"]
    colossus = _unit("COLOSSUS", 10.0, 10.0, tag=2, flying=False, hp=200.0, shield=150.0, radius=1.0)
    assert craft.reach(viking, colossus) == viking.air
    u = _unit("VIKINGFIGHTER", 5.0, 10.0, tag=1, flying=True)
    # Give tuple-compatible position for craft._gap
    u.position = (5.0, 10.0)
    colossus.position = (10.0, 10.0)
    o = craft.order(u, [colossus], lambda x, y: True, prey=[colossus])
    assert o.target is colossus


def test_viking_backoff_respects_in_bounds():
    u = _unit("VIKINGFIGHTER", 98.0, 50.0, tag=1, flying=True, cooldown=20.0)
    u.position = (98.0, 50.0)
    enemy = _unit("CORRUPTOR", 94.0, 50.0, tag=2, flying=True)
    enemy.position = (94.0, 50.0)
    enemy.air_range = 6.0
    o = craft.order(
        u, [enemy], lambda x, y: False,
        in_bounds=lambda x, y: 0.0 < x < 100.0 and 0.0 < y < 100.0,
    )
    assert o.spot is not None
    assert 0.0 < o.spot[0] < 100.0 and 0.0 < o.spot[1] < 100.0


def test_drop_plan_home_phase_times_out_even_if_one_ship_is_at_home():
    plan = DropPlan(team=8, now=0.0)
    plan._go(Phase.HOME, 100.0)
    # One ship is at home (at_home=True) while another still has aboard > 0
    phase = plan.update(
        100.0 + FLY_SECONDS + 1.0, ships=2, aboard=4, on_ground=0, ship_health=1.0,
        at_goal=False, can_land=True, at_home=True,
        team_supply=8.0, defenders=0.0, prey=False,
    )
    assert phase is Phase.DONE


def test_sweep_trims_tours_when_spare_shrinks():
    sw = Sweep(size=3)
    pos = {1: (10.0, 10.0), 2: (11.0, 10.0), 3: (12.0, 10.0)}
    out = sw.targets(pos, spare=3, enemy_start=(90.0, 90.0), expansions=[(50.0, 50.0)], now=100.0)
    assert len(out) == 3
    # Now army shrinks so spare=1; Sweep must trim back to 1
    out2 = sw.targets(pos, spare=1, enemy_start=(90.0, 90.0), expansions=[(50.0, 50.0)], now=101.0)
    assert len(out2) == 1


def test_dodge_escape_respects_walkable():
    # Standing in a spell at (50, 50); only x < 50 is walkable
    spot = escape((50.0, 50.0), 0.375, [(50.0, 50.0, 1.5)], walkable=lambda x, y: x < 50.0)
    assert spot is not None
    assert spot[0] < 50.0


def test_marauder_dispatcher_skips_air_targets():
    from bot.micro.dispatcher import MicroDispatcher

    marauder = _unit("MARAUDER", 10.0, 10.0, tag=1, can_attack_air=False)
    air_foe = _unit("MEDIVAC", 11.0, 10.0, tag=2, flying=True, hp=10.0, hp_max=150.0)
    ground_foe = _unit("MARINE", 14.0, 10.0, tag=3, flying=False, hp=45.0, hp_max=45.0)
    assert MicroDispatcher._nearest(marauder, [air_foe, ground_foe]) is ground_foe
    assert MicroDispatcher._weakest(marauder, [air_foe, ground_foe]) is ground_foe


def test_mech_barracks_cap_not_bypassed_by_growth_barracks():
    planner = MacroPlanner(OPENINGS["mech"])
    planner.orders = Orders(growth="barracks")
    s = MacroState(minerals=2000, vespene=1000, bases=3, barracks=1, factories=3, supply_used=80)
    assert planner.barracks_target(s) <= OPENINGS["mech"].max_barracks_with_mech


def test_starport_single_bare_does_not_emit_both_techlab_and_reactor():
    cfg = replace(OPENINGS["standard"], max_ravens=1, air_response=True)
    planner = MacroPlanner(cfg)
    s = MacroState(
        minerals=3000, vespene=3000, supply_used=100, supply_cap=150, supply_left=50,
        workers=50, ideal_workers=50, bases=3, barracks=5, factories=1,
        starports=1, starports_idle=1, starports_bare_idle=1, medivacs=0,
        enemy_viking_tech=True, game_seconds=500.0,
    )
    emitted = []
    planner._plan_starports(s, lambda intent, **_: emitted.append(intent) or True)
    addons = [i for i in emitted if i in (Intent.BUILD_STARPORT_TECHLAB, Intent.BUILD_STARPORT_REACTOR)]
    assert len(addons) <= 1


def test_wsp_compile_hidden_guard():
    with pytest.raises(ValueError):
        MacroToolNet.wsp(hidden=32)
    net = MacroToolNet.wsp(hidden=33)
    assert net.weights["w1"].shape[1] == 33


def test_backfill_saturation_ratio_uses_22_per_base():
    from bot.macro.strategy import _SCALES

    idx = FEATURES.index("saturation_ratio")
    old_cols = FEATURES[:idx]
    X_old = np.zeros((1, len(old_cols)), dtype=np.float32)
    X_old[0, old_cols.index("workers")] = 22.0 / _SCALES["workers"]
    X_old[0, old_cols.index("bases")] = 1.0 / _SCALES["bases"]
    X_full = backfill_strategy_features(X_old, old_cols)
    assert abs(float(X_full[0, idx]) - 1.0) < 1e-4


def test_starports_prioritized_over_factories_when_air_urgent():
    from bot.macro.scouting import composition

    planner = MacroPlanner(OPENINGS["mech"])
    # Tight gas (150g): enough for 1 Viking (75g) or 1 Tank (125g), NOT both!
    # With enemy Liberators on the field, Starport must get gas BEFORE Factory.
    s = MacroState(
        minerals=900, vespene=130, supply_used=100, supply_cap=150, supply_left=50,
        workers=50, ideal_workers=50, bases=5, supply_depots=10, barracks=2,
        refineries=10, engineering_bays=1, armories=2, factories=6,
        factory_techlabs=6, factory_techlab_slots_free=2, starports=2, starports_idle=1,
        vikings=2, enemy_composition=composition({"LIBERATOR": 12.0}),
        game_seconds=600.0,
    )
    intents = [getattr(o, "intent", o) for o in planner.plan(s)]
    assert Intent.TRAIN_VIKING in intents


def test_bio_builds_factory_for_medivacs_after_5min_even_if_stim_delayed():
    planner = MacroPlanner(OPENINGS["standard"])
    s = MacroState(
        minerals=800, vespene=200, supply_used=60, supply_cap=90, supply_left=30,
        workers=36, ideal_workers=32, bases=2, barracks=5, bunkers=1,
        supply_depots=6, factories=0, stimpack_done=False, stimpack_pending=False,
        game_seconds=320.0,
    )
    intents = [getattr(o, "intent", o) for o in planner.plan(s)]
    assert Intent.BUILD_FACTORY in intents


def test_surrender_leaves_on_total_collapse_even_with_5pct_winrate():
    from bot.macro.surrender import Surrender

    fake_wr = SimpleNamespace(give_up_below=0.008, chance=lambda pos: 0.06)
    s = Surrender(win_rate=fake_wr)
    # 27 minutes, 1 supply, 0 workers, 1 army vs 50 enemy, winrate=6% due to stranded gas
    assert s.update(1620.0, 1.0, 1.0, 50.0, np.zeros(5), workers=0) is None
    assert s.update(1636.0, 1.0, 1.0, 50.0, np.zeros(5), workers=0) == "gg"
    assert s.update(1640.0, 1.0, 1.0, 50.0, np.zeros(5), workers=0) == "leave"


