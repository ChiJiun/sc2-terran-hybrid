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
