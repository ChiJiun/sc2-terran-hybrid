"""Regression tests for realtime (--watch) worker scheduling and no-advice macro mode."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest


def test_realtime_watch_uses_contiguous_step_index_and_never_skips_chores():
    """In realtime=True (--watch), game_loop advances irregularly across 4-frame throttles.

    Passing raw `iteration` to `_step` phase-locked `iteration % 8 == 0` (distribute_workers
    / mine / fill_refineries) and caused massive idle workers. Contiguous `_rt_step` must
    fire every chore cadence reliably regardless of raw iteration parity.
    """
    pytest.importorskip("sc2")
    from bot.hybrid_bot import CHORES_EVERY_N_STEPS, STEP_FRAMES, TerranHybridBot
    bot = TerranHybridBot(micro_mode="scripted")
    bot.realtime = True
    bot.executor = SimpleNamespace()
    bot.dispatcher = SimpleNamespace()
    bot._last_rt_loop = -STEP_FRAMES
    bot._rt_step = 0

    seen: list[int] = []

    async def fake_step(step_idx: int) -> None:
        seen.append(step_idx)

    bot._step = fake_step  # type: ignore[method-assign]

    # Simulate realtime=True where on_step wakes on odd/irregular iterations and loops
    # so raw iteration is NEVER a multiple of 8 when the 4-frame gate opens.
    raw_loops = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 25, 29, 33, 37, 41, 45, 49, 53]
    async def run() -> None:
        for i, loop in enumerate(raw_loops):
            bot.state = SimpleNamespace(game_loop=loop)
            await bot.on_step(i * 2 + 1)  # always odd raw iteration!

    asyncio.run(run())

    assert seen == list(range(len(seen)))
    assert len(seen) >= 12
    assert any(s % CHORES_EVERY_N_STEPS == 0 for s in seen)
    assert any(s % CHORES_EVERY_N_STEPS == CHORES_EVERY_N_STEPS // 2 for s in seen)


def test_macro_tools_no_advice_env_disables_advice(monkeypatch: pytest.MonkeyPatch):
    """MACRO_TOOLS_NO_ADVICE=1 must construct ToolPicker with use_advice=False."""
    pytest.importorskip("sc2")
    from bot.hybrid_bot import TerranHybridBot

    bot = TerranHybridBot(micro_mode="scripted")
    monkeypatch.setenv("MACRO_TOOLS_NO_ADVICE", "1")
    monkeypatch.delenv("MACRO_TOOLS_RECORD", raising=False)
    monkeypatch.delenv("MACRO_TOOLS_EXPLORE", raising=False)
    bot._load_tool_picker()
    if bot.tool_picker is not None:
        assert bot.tool_picker.use_advice is False


def test_shipped_winrate_opening_is_balanced_near_50pct():
    """Shipped winrate.npz must open near 50% (45%-58%) across all 3 races (no ~25% bias)."""
    from pathlib import Path

    from bot.macro.build_order import MacroPlanner, MacroState
    from bot.macro.strategy import features
    from bot.macro.winrate import WinRate

    path = Path("models/winrate.npz")
    if not path.exists():
        pytest.skip("models/winrate.npz not present")
    wr = WinRate.load(str(path))
    for race in ("Terran", "Protoss", "Zerg"):
        s = MacroState(
            game_seconds=5.0, minerals=50, supply_used=12, supply_cap=15,
            supply_left=3, workers=12, ideal_workers=16, bases=1,
        )
        p = float(wr.chance(features(s, MacroPlanner(), race, 135.0)))
        assert 0.45 <= p <= 0.58, f"Opening winrate vs {race} drifted to {p:.1%}"
