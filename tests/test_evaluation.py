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


def test_no_games_gives_the_uninformative_interval():
    """Zero games say nothing, so the interval is all of [0, 1].

    It used to be (0, 0), which let ``compare`` call the other arm better on no
    evidence (see ``test_an_arm_with_no_valid_games_is_never_beaten``).
    """
    assert wilson_interval(0, 0) == (0.0, 1.0)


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
    assert r.confidence_interval == (0.0, 1.0)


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


# --------------------------------------------------------------------------
# errored games, ties and unequal arms
# --------------------------------------------------------------------------


def errored(label: str, n: int) -> list:
    return [MatchResult("Zerg/Hard", label, False, 0.0, error="engine crashed") for _ in range(n)]


def test_errored_games_do_not_widen_or_shift_the_interval():
    """The interval must be computed from valid games only."""
    clean = report("rl", wins=6, losses=4)
    noisy = report("rl", wins=6, losses=4)
    noisy.results += errored("rl", 5)
    assert noisy.confidence_interval == clean.confidence_interval
    assert noisy.win_rate == clean.win_rate


def test_errored_games_are_not_counted_as_losses_in_wins_either():
    """``won`` is False on an errored record; it must not leak into anything."""
    r = EvalReport(label="rl")
    r.results.append(MatchResult("Zerg/Hard", "rl", True, 0.0, error="crashed after winning?"))
    assert r.wins == 0 and r.played == 0 and r.errors == 1


def test_an_arm_with_no_valid_games_is_never_beaten():
    """All games errored is no evidence; it used to read as a 0% arm."""
    good = report("scripted", wins=5, losses=5)
    broken = EvalReport(label="rl", results=errored("rl", 10))
    verdict = compare(broken, good)
    assert verdict["separated"] is False
    assert "no valid games" in verdict["verdict"]
    assert any("10 errored" in w for w in verdict["warnings"])


def test_compare_handles_unequal_sample_sizes():
    """Each arm's interval reflects its own sample; nothing is padded or cut."""
    big = report("scripted", wins=50, losses=150)  # 25% of 200
    small = report("rl", wins=9, losses=1)  # 90% of 10
    verdict = compare(small, big)
    assert verdict["a_played"] == 10 and verdict["b_played"] == 200
    assert verdict["separated"] is True
    assert verdict["verdict"] == "rl is better"
    # The same 90% on 5 games is not enough.
    tiny = report("rl", wins=4, losses=1)
    assert compare(tiny, report("scripted", wins=2, losses=3))["separated"] is False


def test_compare_flags_errors_but_ignores_them_in_the_verdict():
    a = report("rl", wins=10, losses=10)
    a.results += errored("rl", 4)
    b = report("scripted", wins=10, losses=10)
    verdict = compare(a, b)
    assert verdict["a_errors"] == 4 and verdict["b_errors"] == 0
    assert verdict["a_win_rate"] == pytest.approx(0.5)
    assert verdict["warnings"] and "rl" in verdict["warnings"][0]


def test_ties_count_as_played_non_wins():
    r = report("rl", wins=3, losses=1)
    r.results.append(MatchResult("Zerg/Hard", "rl", False, 1800.0, result="Tie"))
    assert r.played == 5 and r.ties == 1 and r.wins == 3
    assert "1 tied" in r.summary()


def test_difference_interval_brackets_the_delta_and_handles_extremes():
    from evaluation.arena import difference_interval

    lo, hi = difference_interval(15, 20, 8, 20)
    assert lo < 0.35 < hi
    lo, hi = difference_interval(20, 20, 0, 20)
    assert 0.0 < lo <= hi <= 1.0
    assert difference_interval(0, 0, 3, 5) == (-1.0, 1.0)


def test_match_result_round_trips_from_a_dict_with_extra_keys():
    d = {"opponent": "Zerg/Hard", "micro_mode": "rl", "won": True, "result": "Victory",
         "unknown_future_field": 1}
    r = MatchResult.from_dict(d)
    assert r.won and r.result == "Victory"


# --------------------------------------------------------------------------
# outcome classification (what play_match decides after a game)
# --------------------------------------------------------------------------


def classify(**overrides):
    from evaluation.arena import classify_outcome

    kw = dict(requested_mode="rl", outcome="Victory", bot_exception=None,
              bot_started=True, final_mode="rl", policy_loaded=True)
    kw.update(overrides)
    return classify_outcome(**kw)


def test_classify_a_clean_win_loss_and_tie():
    assert classify() == (True, None)
    assert classify(outcome="Defeat") == (False, None)
    assert classify(outcome="Tie") == (False, None)


def test_classify_an_exception_in_on_start_is_an_error_not_a_defeat():
    """burnysc2 reports an on_start crash as Result.Defeat."""
    won, error = classify(outcome="Defeat", bot_exception="on_start raised KeyError()",
                          bot_started=False)
    assert won is False and "on_start" in error


def test_classify_rl_fallbacks_are_errors():
    """An 'rl' game that was really played by scripted micro is not an rl sample."""
    assert "did not load" in classify(policy_loaded=False, final_mode="scripted")[1]
    assert "switched to scripted" in classify(final_mode="scripted")[1]
    # Scripted arms are unaffected by policy state.
    assert classify(requested_mode="scripted", policy_loaded=False,
                    final_mode="scripted") == (True, None)


def test_classify_missing_result_is_an_error():
    assert classify(outcome=None)[1] is not None
    assert classify(outcome="Undecided")[1] is not None


# --------------------------------------------------------------------------
# a failure after the game ended (replay save) keeps the outcome
# --------------------------------------------------------------------------


def _fake_match(monkeypatch, run_game):
    """play_match with SC2 replaced: run_game(bot) stands in for the engine."""
    sc2_main = pytest.importorskip("sc2.main")
    from sc2 import maps
    from sc2.bot_ai import BotAI

    import evaluation.arena as arena

    class FakeBot(BotAI):
        def __init__(self):
            super().__init__()
            self.eval_exception = None
            self.eval_started = True
            self.eval_result = None
            self.micro_mode = "rl"
            self.policy = object()

    bot = FakeBot()
    monkeypatch.setattr(arena, "_instrumented_bot", lambda mode, model: bot)
    monkeypatch.setattr(maps, "get", lambda name: name)
    monkeypatch.setattr(sc2_main, "run_game", lambda *a, **kw: run_game(bot, kw))
    return arena.play_match


def test_replay_save_failure_after_the_game_keeps_the_result(monkeypatch, tmp_path):
    """burnysc2 saves the replay after on_end; a long rl game's replay can
    exceed the websocket cap and raise there. The game itself is valid."""
    from sc2.protocol import ConnectionAlreadyClosedError

    replay = tmp_path / "g.SC2Replay"

    def run_game(bot, kw):
        assert kw["save_replay_as"] == str(replay)
        bot.eval_result = "Victory"  # what EvalBot.on_end records
        raise ConnectionAlreadyClosedError("Game has already ended")

    play_match = _fake_match(monkeypatch, run_game)
    r = play_match("AutomatonLE", "Hard", "rl", model_path="m.onnx",
                   save_replay_as=str(replay))
    assert r.error is None and r.won and r.result == "Victory"
    assert r.replay is None
    assert "Game has already ended" in r.details["post_game_error"]


def test_failure_before_the_game_ended_is_still_an_error(monkeypatch):
    play_match = _fake_match(monkeypatch, lambda bot, kw: _closed())
    r = play_match("AutomatonLE", "Hard", "rl", model_path="m.onnx")
    assert r.error and "Connection already closed" in r.error
    assert not r.won


def _closed():
    from sc2.protocol import ConnectionAlreadyClosedError

    raise ConnectionAlreadyClosedError("Connection already closed.")


def test_eval_bot_records_the_result_handed_to_on_end():
    import asyncio

    pytest.importorskip("sc2")
    from sc2.data import Result

    from evaluation.arena import _instrumented_bot

    bot = _instrumented_bot("scripted", None)
    assert bot.eval_result is None
    try:
        asyncio.run(bot.on_end(Result.Victory))
    except Exception:
        pass  # the base on_end reads game state this test has none of
    assert bot.eval_result == "Victory"


def test_websocket_cap_is_raised_while_a_game_runs(monkeypatch):
    import aiohttp

    original = aiohttp.ClientSession.ws_connect

    def run_game(bot, kw):
        assert aiohttp.ClientSession.ws_connect is not original
        bot.eval_result = "Defeat"
        return None

    play_match = _fake_match(monkeypatch, run_game)
    play_match("AutomatonLE", "Hard", "rl", model_path="m.onnx")
    assert aiohttp.ClientSession.ws_connect is original


def test_larger_ws_messages_receives_a_message_over_4_mib():
    """End to end against a real websocket: aiohttp's default 4 MiB cap is the
    one burnysc2 hits when fetching a large replay."""
    import asyncio

    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp import web

    from evaluation.arena import larger_ws_messages

    payload = b"x" * (5 * 1024 * 1024)

    async def handler(request):
        ws = web.WebSocketResponse(max_msg_size=0)
        await ws.prepare(request)
        await ws.receive()
        await ws.send_bytes(payload)
        await ws.close()
        return ws

    async def fetch(url):
        async with aiohttp.ClientSession() as session:
            ws = await session.ws_connect(url)
            await ws.send_bytes(b"go")
            try:
                return len(await ws.receive_bytes())
            except TypeError:  # aiohttp's WSMessageTypeError on an oversized frame
                return None
            finally:
                await ws.close()

    async def scenario():
        app = web.Application()
        app.router.add_get("/ws", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        url = f"http://127.0.0.1:{port}/ws"
        try:
            default = await fetch(url)
            with larger_ws_messages():
                raised = await fetch(url)
        finally:
            await runner.cleanup()
        return default, raised

    default, raised = asyncio.run(scenario())
    assert default is None  # reproduces the failure
    assert raised == len(payload)
