"""Tests for offline SC2 replay command extraction (train/replay_commands.py)."""

from __future__ import annotations

from bot.macro.build_order import Intent
from bot.macro.tools import TOOLS
from train.replay_commands import (
    ABILITY_TO_INTENT,
    TACTICAL_ABILITIES,
    classify_ability,
)


def test_all_mapped_intents_are_valid_macro_tools():
    tool_set = set(TOOLS)
    for ability, intent in ABILITY_TO_INTENT.items():
        assert isinstance(intent, Intent)
        assert intent in tool_set, f"{ability} -> {intent} is not in bot.macro.tools.TOOLS"


def test_classify_ability_buckets():
    assert classify_ability("TrainMarine") == "macro"
    assert classify_ability("BuildCommandCenter") == "macro"
    assert classify_ability("UseStimpack") == "tactic"
    assert classify_ability("MedivacSpeedBoost") == "tactic"
    assert classify_ability("UnloadTargetMedivac") == "tactic"
    assert classify_ability("SiegeMode") == "tactic"
    assert classify_ability("Attack") == "micro"
    assert classify_ability("RightClick") == "micro"
    assert "UnloadTargetMedivac" in TACTICAL_ABILITIES
