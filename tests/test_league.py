"""Tests for the v1.5.0 league & PFSP opponent sampling utilities."""

from __future__ import annotations

import pytest

from evaluation.league import LEAGUE_PROFILES, pfsp_weights


def test_pfsp_weights_prioritize_harder_opponents():
    w = pfsp_weights({"easy": 0.95, "medium": 0.50, "hard": 0.10})
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["hard"] > w["medium"] > w["easy"] > 0.0


def test_pfsp_weights_handles_empty_and_perfect():
    assert pfsp_weights({}) == {}
    w = pfsp_weights({"a": 1.0, "b": 1.0})
    assert w["a"] == pytest.approx(0.5)
    assert w["b"] == pytest.approx(0.5)


def test_league_profiles_have_required_keys():
    for name, prof in LEAGUE_PROFILES.items():
        if "sparring" in prof:
            assert isinstance(prof["sparring"], str) and prof["sparring"]
            continue
        for key in ("opening", "micro", "strategy", "macro_tools", "battle"):
            assert key in prof, f"{name} missing {key}"
