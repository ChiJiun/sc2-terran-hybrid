"""Tests for evaluation statistics.

The A/B comparison is how we will decide whether the RL policy was worth
building, so the statistics have to be trustworthy. In particular the comparison
must refuse to declare a winner on noise -- an over-eager verdict here would
send us down the wrong path with apparent evidence.
"""

from __future__ import annotations

import json

import pytest

from evaluation.arena import (
    EvalReport,
    MatchResult,
    compare,
    wilson_interval,
    write_report,
)


def report(label: str, wins: int, losses: int, seconds: float = 600.0) -> EvalReport:
    r = EvalReport(label=label)
    for _ in range(wins):
        r.results.append(MatchResult("Zerg/Hard", "rl", True, seconds))
    for _ in range(losses):
        r.results.append(MatchResult("Zerg/Hard", "rl", False, seconds))
    return r


# --------------------------------------------------------------------------
# Wilson interval
# --------------------------------------------------------------------------


def test_no_games_gives_a_degenerate_interval():
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_interval_brackets_the_point_estimate():
    lo, hi = wilson_interval(6, 10)
    assert lo < 0.6 < hi


def test_interval_never_escapes_zero_to_one():
    """The normal approximation does escape, which is why we use Wilson."""
    for wins, total in ((0, 5), (5, 5), (1, 100), (99, 100), (0, 1), (1, 1)):
        lo, hi = wilson_interval(wins, total)
        assert 0.0 <= lo <= hi <= 1.0, f"{wins}/{total} gave [{lo}, {hi}]"


def test_more_games_narrow_the_interval():
    narrow = wilson_interval(600, 1000)
    wide = wilson_interval(6, 10)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_a_perfect_record_still_admits_uncertainty():
    """20/20 does not prove a 100% win rate, and the interval must say so."""
    lo, hi = wilson_interval(20, 20)
    assert hi == pytest.approx(1.0, abs=1e-9)
    assert lo < 0.95


def test_matches_a_known_reference_value():
    """Wilson 95% CI for 5/10 is approximately [0.237, 0.763]."""
    lo, hi = wilson_interval(5, 10)
    assert lo == pytest.approx(0.237, abs=0.005)
    assert hi == pytest.approx(0.763, abs=0.005)


# --------------------------------------------------------------------------
# report aggregation
# --------------------------------------------------------------------------


def test_counts_wins_and_games():
    r = report("rl", wins=7, losses=3)
    assert r.played == 10
    assert r.wins == 7
    assert r.win_rate == pytest.approx(0.7)


def test_errored_games_are_excluded_from_the_win_rate():
    """A crash is not a loss; counting it as one would slander a fine policy."""
    r = report("rl", wins=5, losses=5)
    r.results.append(MatchResult("Zerg/Hard", "rl", False, 0.0, error="engine timeout"))
    assert r.played == 10
    assert r.errors == 1
    assert r.win_rate == pytest.approx(0.5)


def test_empty_report_does_not_divide_by_zero():
    r = EvalReport(label="nothing")
    assert r.win_rate == 0.0
    assert r.median_game_seconds == 0.0
    assert r.confidence_interval == (0.0, 0.0)


def test_median_duration_is_reported():
    r = EvalReport(label="rl")
    for s in (300.0, 600.0, 900.0):
        r.results.append(MatchResult("Zerg/Hard", "rl", True, s))
    assert r.median_game_seconds == pytest.approx(600.0)


def test_summary_shows_the_interval_and_flags_errors():
    r = report("rl vs Hard", wins=7, losses=3)
    assert "95% CI" in r.summary()
    assert "errored" not in r.summary()

    r.results.append(MatchResult("Zerg/Hard", "rl", False, 0.0, error="boom"))
    assert "1 errored" in r.summary()


# --------------------------------------------------------------------------
# A/B comparison
# --------------------------------------------------------------------------


def test_declares_a_winner_when_the_gap_is_large_and_the_sample_big():
    rl = report("rl", wins=180, losses=20)
    scripted = report("scripted", wins=100, losses=100)
    verdict = compare(rl, scripted)
    assert verdict["separated"] is True
    assert verdict["delta"] > 0
    assert "rl is better" == verdict["verdict"]


def test_refuses_to_declare_a_winner_on_a_small_sample():
    """12/20 vs 10/20 looks like progress and is not.

    This is the test that stops us shipping a policy on the strength of twenty
    lucky games.
    """
    rl = report("rl", wins=12, losses=8)
    scripted = report("scripted", wins=10, losses=10)
    verdict = compare(rl, scripted)
    assert verdict["separated"] is False
    assert "inconclusive" in verdict["verdict"]


def test_detects_a_regression_not_just_an_improvement():
    rl = report("rl", wins=40, losses=160)
    scripted = report("scripted", wins=120, losses=80)
    verdict = compare(rl, scripted)
    assert verdict["separated"] is True
    assert verdict["delta"] < 0
    assert "scripted is better" == verdict["verdict"]


def test_identical_arms_are_inconclusive():
    a = report("a", wins=50, losses=50)
    b = report("b", wins=50, losses=50)
    assert compare(a, b)["separated"] is False


# --------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------


def test_written_report_round_trips_as_json(tmp_path):
    rl = report("rl", wins=7, losses=3)
    scripted = report("scripted", wins=5, losses=5)
    path = write_report(
        tmp_path / "eval.json", [rl, scripted], extra={"comparison": compare(rl, scripted)}
    )
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert len(payload["reports"]) == 2
    assert payload["reports"][0]["wins"] == 7
    assert payload["reports"][0]["win_rate"] == pytest.approx(0.7)
    assert "ci_low" in payload["reports"][0]
    assert payload["comparison"]["a"] == "rl"
    assert len(payload["reports"][0]["results"]) == 10


def test_write_report_creates_missing_directories(tmp_path):
    path = write_report(tmp_path / "deep" / "nested" / "eval.json", [report("rl", 1, 0)])
    assert path.exists()
