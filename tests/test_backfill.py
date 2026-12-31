"""Tests for schema-safe feature projection, historical backfill, and range/splash-aware low-HP micro."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from bot.macro.backfill import backfill_strategy_features
from bot.macro.build_order import MacroPlanner, MacroState
from bot.macro.strategy import FEATURES, features
from bot.macro.tool_policy import TOOL_FEATURES, MacroToolNet, encode_step
from bot.macro.tools import Toolbox
from bot.micro.actions import ACTION_DIM, MicroAction
from bot.micro.encoder import (
    ENEMY_SLICE,
    NUM_ENEMY_SLOTS,
    OBS_DIM,
    TACTIC_ENEMY_DIMS,
    TACTIC_SLICE,
)
from train.imitate import overlay_low_hp


def test_shipped_macro_tools_onnx_loads_and_runs_after_feature_growth() -> None:
    path = Path(__file__).resolve().parents[1] / "models" / "macro_tools.onnx"
    net = MacroToolNet.load(str(path))
    state = MacroState(minerals=200, vespene=100, supply_used=30, supply_cap=46, supply_left=16, workers=24, bases=2, barracks=2)
    planner = MacroPlanner()
    box = Toolbox(state)
    x = encode_step(box, planner, "Zerg", 120.0, picks_so_far=0, rule_next=None)
    assert x.shape == (len(TOOL_FEATURES),)
    mask = np.ones(len(net._onnx.meta("tools")), dtype=bool)
    probs = net.probabilities(x, mask)
    assert np.isclose(float(probs.sum()), 1.0, atol=1e-5)
    assert (probs >= 0.0).all()


def test_backfill_reconstructs_archetype_and_economy_ratios() -> None:
    state = MacroState(
        game_seconds=180.0,
        minerals=500,
        vespene=100,
        supply_used=40,
        workers=30,
        ideal_workers=40,
        bases=2,
        enemy_bases=1,
        proxies=2,
    )
    planner = MacroPlanner()
    planner.rush_active = True
    full = features(state, planner, "Protoss", 130.0)

    # Simulate an older recording lacking the last 18 features (saturation..rule_route_*)
    cutoff = len(FEATURES) - 18
    old_names = FEATURES[:cutoff]
    old_x = full[None, :cutoff].copy()
    reconstructed = backfill_strategy_features(old_x, old_names)

    assert reconstructed.shape == (1, len(FEATURES))
    f_idx = {n: i for i, n in enumerate(FEATURES)}
    assert np.isclose(reconstructed[0, f_idx["saturation_ratio"]], 30.0 / 32.0, atol=1e-4)
    assert np.isclose(reconstructed[0, f_idx["bank_ratio"]], 600.0 / (40.0 * 25.0), atol=1e-4)
    assert np.isclose(reconstructed[0, f_idx["net_trade_total"]], 1.5, atol=1e-4)
    assert np.isclose(reconstructed[0, f_idx["trade_efficiency"]], 1.0, atol=1e-4)
    assert reconstructed[0, f_idx["production_capacity"]] > 0.25
    # Verify neutral signed-offset backfill (1.5, never 0.0) on even older schemas
    ancient_cutoff = FEATURES.index("recent_trade")
    ancient = backfill_strategy_features(full[None, :ancient_cutoff].copy(), FEATURES[:ancient_cutoff])
    for col_name in ("recent_trade", "worker_delta", "army_delta", "winrate_delta_30s"):
        assert np.isclose(ancient[0, f_idx[col_name]], 1.5, atol=1e-4)
    arch_probs = np.array([reconstructed[0, f_idx[f"arch_{n}"]] for n in (
        "economic", "one_base_allin", "two_base_timing", "tech_harass", "air_control", "mech_heavy"
    )])
    assert np.isclose(float(arch_probs.sum()), 1.0, atol=1e-4)
    # 1 base + 2 proxies + rush_active at 180s -> ONE_BASE_ALLIN dominates
    assert int(np.argmax(arch_probs)) == 1


def test_race_aware_lesson_loader_masks_only_tvt_army_in_pro_files(tmp_path) -> None:
    from bot.macro.strategy import HEADS, SIZES
    from train.strategy import load_lessons

    x = np.zeros((2, len(FEATURES)), dtype=np.float32)
    x[0, FEATURES.index("against_terran")] = 1.0
    x[1, FEATURES.index("against_zerg")] = 1.0
    masks = np.ones((2, sum(SIZES)), dtype=bool)
    choice = np.ones((2, len(HEADS)), dtype=np.int64)
    pro_file = tmp_path / "pros_2024.npz"
    np.savez(
        pro_file,
        x=x,
        masks=masks,
        choice=choice,
        won=np.array([1.0, 1.0], dtype=np.float32),
        game=np.array([0, 1], dtype=np.int64),
        features=np.array(FEATURES),
    )
    lessons = load_lessons((pro_file, 1.0), mask_tvt_army=True)
    army_idx = list(HEADS).index("army")
    growth_idx = list(HEADS).index("growth")
    assert int(lessons.choice[0, army_idx]) == -1
    assert int(lessons.choice[0, growth_idx]) == 1
    assert int(lessons.choice[1, army_idx]) == 1


def test_range_splash_aware_low_hp_only_pulls_back_against_shorter_non_splash() -> None:
    obs = np.zeros((3, OBS_DIM), dtype=np.float32)
    mask = np.ones((3, ACTION_DIM), dtype=bool)
    mask[:, int(MicroAction.STIM)] = False
    labels = np.full(3, int(MicroAction.ATTACK_BEST), dtype=np.int64)

    e = ENEMY_SLICE.start
    t0 = TACTIC_SLICE.start
    splash_alert_idx = t0 + 1 + NUM_ENEMY_SLOTS * TACTIC_ENEMY_DIMS + 2

    for row in range(3):
        obs[row, 0] = 0.20  # 20% HP (wounded)
        obs[row, 1] = 0.50  # weapon on cooldown
        obs[row, e] = 0.30  # enemy to the East (+dx)
        obs[row, e + 1] = 0.0
        obs[row, e + 3] = 1.0  # enemy present
        obs[row, t0] = 5.0 / 13.0  # own reach = 5 (Marine)

    # Row 0: Roach (reach 4 < 5, no splash) -> MUST pull back West
    obs[0, t0 + 1] = 4.0 / 13.0
    # Row 1: Equal-range Marine (reach 5 == 5, no splash) -> keep ATTACK_BEST
    obs[1, t0 + 1] = 5.0 / 13.0
    # Row 2: Shorter-range front unit, BUT Colossus splash_alert behind -> keep ATTACK_BEST
    obs[2, t0 + 1] = 4.0 / 13.0
    obs[2, splash_alert_idx] = 1.0

    out = overlay_low_hp({"obs": obs, "mask": mask, "label": labels}, low_hp=0.32, range_splash_aware=True)
    assert out[0] != int(MicroAction.ATTACK_BEST)
    assert out[1] == int(MicroAction.ATTACK_BEST)
    assert out[2] == int(MicroAction.ATTACK_BEST)
