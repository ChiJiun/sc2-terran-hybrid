"""Tests for the 1-2s macro tool picker layer (recording, imitation, ONNX export & legality)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bot.macro.build_order import OPENINGS, Intent, MacroPlanner, MacroState
from bot.macro.tool_policy import ACTION_COUNT, TOOL_NAMES, MacroToolNet, ToolPicker
from bot.macro.tools import TOOLS
from train.export import export_macro_tools
from train.macro_tools import fit, load_dataset


def _sample_state() -> MacroState:
    return MacroState(
        game_seconds=180.0,
        minerals=450,
        vespene=150,
        supply_used=30,
        supply_left=16,
        workers=24,
        bases=2,
        townhalls_idle=1,
        barracks=2,
        barracks_slots_free=2,
        barracks_bare_idle=1,
        supply_depots=3,
        orbital_energy_charges=1,
        prices={
            "TRAIN_WORKER": (50, 0),
            "TRAIN_MARINE": (50, 0),
            "BUILD_SUPPLY": (100, 0),
            "BUILD_BARRACKS": (150, 0),
            "BUILD_REFINERY": (75, 0),
            "BUILD_TECHLAB": (50, 25),
            "CALL_MULE": (0, 0),
        },
    )


def test_tool_picker_records_and_trains_onnx_matching_rules(tmp_path: Path):
    planner = MacroPlanner(OPENINGS["standard"])
    state = _sample_state()
    rule_intents = [Intent.CALL_MULE, Intent.TRAIN_WORKER, Intent.TRAIN_MARINE, Intent.DEFEND]

    recorder = ToolPicker(None, record=True)
    for _ in range(4):
        out = recorder.plan(state, planner, "Zerg", 120.0, rule_intents)
        assert out == rule_intents

    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    recorder.save_game(str(rec_dir / "g1.npz"), won=1.0, race="Zerg")

    x, masks, actions = load_dataset(str(rec_dir))
    assert len(actions) >= 12
    net, report = fit(x, masks, actions, epochs=25, lr=5e-3, seed=0)
    assert report["agreement"] >= 0.95

    onnx_path = tmp_path / "macro_tools.onnx"
    export_macro_tools(net, onnx_path)
    loaded = MacroToolNet.load(str(onnx_path))

    picker = ToolPicker(loaded, greedy=True)
    picked = picker.plan(state, planner, "Zerg", 120.0, rule_intents)
    assert picked[-1] == Intent.DEFEND
    assert Intent.CALL_MULE in picked
    assert Intent.TRAIN_WORKER in picked
    assert all(i in (*TOOLS, Intent.DEFEND) for i in picked)


def test_macro_tool_net_respects_legal_mask(tmp_path: Path):
    net = MacroToolNet.fresh(seed=0)
    onnx_path = tmp_path / "fresh_tools.onnx"
    export_macro_tools(net, onnx_path)
    loaded = MacroToolNet.load(str(onnx_path))

    mask = np.zeros(ACTION_COUNT, dtype=bool)
    mask[0] = True  # only STOP legal
    probs = loaded.probabilities(np.zeros(len(loaded._onnx.meta("features")), dtype=np.float32), mask)
    assert probs.shape == (len(TOOL_NAMES),)
    assert np.isclose(probs[0], 1.0)
    assert np.all(probs[1:] == 0.0)


def test_macro_tools_rl_update_and_export(tmp_path: Path):
    from train.macro_tools import load_games, update

    planner = MacroPlanner(OPENINGS["standard"])
    state = _sample_state()
    rule_intents = [Intent.CALL_MULE, Intent.TRAIN_WORKER, Intent.TRAIN_MARINE, Intent.DEFEND]

    base = MacroToolNet.fresh(seed=2)
    rec_dir = tmp_path / "rl_rec"
    rec_dir.mkdir()
    for i, won in enumerate((1.0, 0.0)):
        picker = ToolPicker(base, record=True, greedy=False, seed=i)
        for _ in range(3):
            picker.plan(state, planner, "Zerg", 120.0, rule_intents)
        picker.save_game(str(rec_dir / f"g{i}.npz"), won=won, race="Zerg")

    x, masks, actions, log_p, won, game_ids = load_games(str(rec_dir))
    updated, report = update(base, x, masks, actions, log_p, won, game_ids=game_ids, epochs=3, lr=1e-3)
    assert report["rows"] == len(actions)
    onnx_path = tmp_path / "rl_tools.onnx"
    export_macro_tools(updated, onnx_path)
    loaded = MacroToolNet.load(str(onnx_path))
    assert np.allclose(
        updated.probabilities(x[0], masks[0]),
        loaded.probabilities(x[0], masks[0]),
        atol=1e-5,
    )


def test_vision_tools_hold_tower_and_scout_map():
    from bot.macro.tools import Toolbox

    state = _sample_state()
    state.game_seconds = 240.0
    state.marines = 12
    state.watchtowers_unheld = 1
    state.map_scout_ready = True
    state.enemy_army_unseen_seconds = 60.0

    box = Toolbox(state)
    assert box.can(Intent.HOLD_TOWER)
    assert box.can(Intent.SCOUT_MAP)
    box.use(Intent.HOLD_TOWER)
    assert not box.can(Intent.HOLD_TOWER)
    box.use(Intent.SCOUT_MAP)
    assert not box.can(Intent.SCOUT_MAP)

    planner = MacroPlanner(OPENINGS["standard"])
    plan = planner.plan(state)
    assert Intent.HOLD_TOWER in plan
    assert Intent.SCOUT_MAP in plan

    # Under attack at home: do not advise sending spare Marines away.
    state.enemy_in_our_base = True
    plan_home = planner.plan(state)
    assert Intent.HOLD_TOWER not in plan_home
    assert Intent.SCOUT_MAP not in plan_home

