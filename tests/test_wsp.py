"""Tests for Differentiable Looped Weight-Space Programming (Diff-LoopedWSP)."""

from __future__ import annotations

import numpy as np
import pytest

from bot.macro.build_order import OPENINGS, Intent, MacroPlanner, MacroState
from bot.macro.scouting import Composition, Opening
from bot.macro.strategy import FEATURES, HEADS, StrategyNet, features, legal
from bot.macro.tool_policy import MacroToolNet, ToolPicker
from bot.macro.wsp import compile_wsp_strategy_heads


def test_wsp_macro_tools_picks_reaper_safe_marine_without_rule_advice() -> None:
    picker = ToolPicker(MacroToolNet.wsp(), greedy=True, use_advice=False)
    state = MacroState(
        game_seconds=95.0,
        minerals=100,
        vespene=60,
        supply_used=19,
        supply_cap=23,
        supply_left=4,
        workers=17,
        ideal_workers=16,
        bases=1,
        supply_depots=1,
        barracks=1,
        barracks_bare_idle=1,
        barracks_slots_free=1,
        marines=0,
        enemy_opening=Opening.UNKNOWN,
    )
    picked = picker.plan(state, MacroPlanner(), "Terran", 130.0, [Intent.RALLY])
    assert Intent.TRAIN_MARINE in picked
    assert Intent.BUILD_REACTOR not in picked


def test_wsp_macro_tools_drains_late_gas_into_tanks_and_self_inhibits_expand_in_loop() -> None:
    picker = ToolPicker(MacroToolNet.wsp(), greedy=True, use_advice=False)
    state = MacroState(
        game_seconds=540.0,
        minerals=1200,
        vespene=900,
        supply_used=110,
        supply_cap=140,
        supply_left=30,
        workers=66,
        ideal_workers=60,
        bases=3,
        supply_depots=12,
        barracks=6,
        factories=2,
        factory_techlabs=2,
        factory_techlab_slots_free=2,
        tanks=0,
        stimpack_done=True,
    )
    picked = picker.plan(state, MacroPlanner(), "Zerg", 135.0, [Intent.RALLY])
    assert Intent.TRAIN_TANK in picked
    # LoopedWSP picked_EXPAND scratchpad register must prevent queuing multiple EXPANDs in 1 tick
    assert picked.count(Intent.EXPAND) <= 1


def test_wsp_macro_tools_builds_standby_starport_and_anti_air_vikings_without_advice() -> None:
    picker = ToolPicker(MacroToolNet.wsp(), greedy=True, use_advice=False)
    mech_planner = MacroPlanner(OPENINGS["mech"])
    need_port = MacroState(
        game_seconds=360.0,
        minerals=400,
        vespene=300,
        supply_used=64,
        supply_cap=78,
        supply_left=14,
        workers=42,
        ideal_workers=44,
        bases=2,
        supply_depots=6,
        barracks=2,
        factories=3,
        tanks=3,
        starports=0,
    )
    picked_port = picker.plan(need_port, mech_planner, "Terran", 130.0, [Intent.RALLY])
    assert Intent.BUILD_STARPORT in picked_port

    need_viking = MacroState(
        game_seconds=420.0,
        minerals=400,
        vespene=300,
        supply_used=74,
        supply_cap=90,
        supply_left=16,
        workers=44,
        ideal_workers=44,
        bases=2,
        supply_depots=7,
        barracks=2,
        factories=3,
        tanks=4,
        starports=1,
        starports_idle=1,
        enemy_viking_tech=True,
        enemy_composition=Composition(air=10.0, viking_prey=8.0),
    )
    picked_vik = picker.plan(need_viking, mech_planner, "Terran", 130.0, [Intent.RALLY])
    assert Intent.TRAIN_VIKING in picked_vik


def test_wsp_compiled_weights_remain_smooth_and_differentiable() -> None:
    torch = pytest.importorskip("torch")
    net = MacroToolNet.wsp(hidden=64)
    w1 = torch.tensor(net.weights["w1"], requires_grad=True)
    b1 = torch.tensor(net.weights["b1"], requires_grad=True)
    w2 = torch.tensor(net.weights["w2"], requires_grad=True)
    b2 = torch.tensor(net.weights["b2"], requires_grad=True)
    x = torch.ones((4, w1.shape[0]), dtype=torch.float32) * 0.25
    logits = torch.tanh(x @ w1 + b1) @ w2 + b2
    loss = logits.pow(2).mean()
    loss.backward()
    assert float(w1.grad.abs().sum()) > 0.0
    assert float(b1.grad.abs().sum()) > 0.0
    assert float(w2.grad.abs().sum()) > 0.0


def test_wsp_strategy_heads_encode_tempo_and_route_from_raw_state() -> None:
    base = StrategyNet.fresh().deciding()
    net = StrategyNet(compile_wsp_strategy_heads(base.weights, FEATURES, HEADS), decides=True)
    planner = MacroPlanner()

    econ_zerg = MacroState(
        game_seconds=200.0,
        bases=2,
        barracks=3,
        workers=30,
        enemy_opening=Opening.ECONOMIC,
        enemy_bases=2,
    )
    p_ez = net.probabilities(
        features(econ_zerg, planner, "Zerg", 140.0),
        legal(econ_zerg, planner, start=False, decides=True),
    )
    tempo_idx = list(HEADS).index("tempo")
    assert HEADS["tempo"][int(np.argmax(p_ez[tempo_idx]))] == "greedy"

    heavy_map = MacroState(
        game_seconds=500.0,
        bases=3,
        barracks=5,
        enemy_bases=3,
        enemy_army_supply_known=45.0,
    )
    p_hm = net.probabilities(
        features(heavy_map, planner, "Terran", 140.0),
        legal(heavy_map, planner, start=False, decides=True),
    )
    route_idx = list(HEADS).index("route")
    assert HEADS["route"][int(np.argmax(p_hm[route_idx]))] == "flank"
