"""Batch match evaluation and win-rate reporting.

Two things this does that a naive win counter does not:

* reports a **confidence interval**. Twenty games is a small sample; "60% win
  rate" over 20 games is compatible with anything from 39% to 78%, so quoting
  the point estimate alone invites reading noise as progress.
* runs the **same bot** under both micro modes, so an A/B comparison isolates
  the micro decision function rather than confounding it with anything else.

Errored games are never counted as losses. A game is "errored" when it did not
produce a trustworthy outcome: the engine crashed, the bot raised (burnysc2
turns an exception in ``on_start`` into a silent Defeat, so this module watches
for it), or an ``rl`` game quietly fell back to scripted micro. They are
reported separately and excluded from both the win rate and its interval.

Command line (needs StarCraft II for ``run``; ``report`` does not)::

    python -m evaluation.arena run --name smoke --micro scripted \\
        --maps AutomatonLE --race Zerg --difficulty Hard --games 2
    python -m evaluation.arena report evaluation/reports/smoke

See ``evaluation/batch.py`` for batching, parallelism and resume.
"""

from __future__ import annotations

import json
import math
import os
import statistics
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class MatchResult:
    opponent: str
    micro_mode: str
    won: bool
    game_seconds: float = 0.0
    error: Optional[str] = None
    # Fields below were added for the batch runner; all optional so older
    # positional construction keeps working.
    result: str = ""
    """``Victory`` / ``Defeat`` / ``Tie`` as reported by the engine."""
    map_name: str = ""
    replay: Optional[str] = None
    details: dict = field(default_factory=dict)

    @property
    def tied(self) -> bool:
        return self.error is None and self.result == "Tie"

    @classmethod
    def from_dict(cls, d: dict) -> "MatchResult":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class EvalReport:
    label: str
    results: list = field(default_factory=list)

    @property
    def played(self) -> int:
        """Games with a trustworthy outcome. Errored games are not played games."""
        return sum(1 for r in self.results if r.error is None)

    @property
    def wins(self) -> int:
        return sum(1 for r in self.results if r.error is None and r.won)

    @property
    def ties(self) -> int:
        """Counted in ``played`` and as a non-win: the bot failed to win."""
        return sum(1 for r in self.results if r.tied)

    @property
    def errors(self) -> int:
        return sum(1 for r in self.results if r.error is not None)

    @property
    def win_rate(self) -> float:
        return self.wins / self.played if self.played else 0.0

    @property
    def confidence_interval(self) -> tuple[float, float]:
        return wilson_interval(self.wins, self.played)

    @property
    def median_game_seconds(self) -> float:
        durations = [r.game_seconds for r in self.results if r.error is None]
        return statistics.median(durations) if durations else 0.0

    def summary(self) -> str:
        lo, hi = self.confidence_interval
        return (
            f"{self.label:<28} {self.wins:>3}/{self.played:<3} "
            f"{self.win_rate:6.1%}  95% CI [{lo:5.1%}, {hi:5.1%}]  "
            f"median {self.median_game_seconds / 60:.1f} min"
            + (f"  ({self.ties} tied)" if self.ties else "")
            + (f"  ({self.errors} errored)" if self.errors else "")
        )

    def to_dict(self) -> dict:
        lo, hi = self.confidence_interval
        return {
            "label": self.label,
            "played": self.played,
            "wins": self.wins,
            "ties": self.ties,
            "errors": self.errors,
            "win_rate": self.win_rate,
            "ci_low": lo,
            "ci_high": hi,
            "median_game_seconds": self.median_game_seconds,
            "results": [asdict(r) for r in self.results],
        }


def wilson_interval(wins: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion.

    Wilson rather than the textbook normal approximation because our samples are
    small and the rates are often near 0 or 1, exactly where the normal
    approximation produces intervals that extend past 0% or 100%.

    With no games the interval is the whole of [0, 1]: zero games say nothing,
    and a degenerate [0, 0] would let ``compare`` declare the *other* arm
    better on no evidence at all.
    """
    if total == 0:
        return (0.0, 1.0)
    p = wins / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = (z / denom) * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def difference_interval(
    a_wins: int, a_total: int, b_wins: int, b_total: int, z: float = 1.96
) -> tuple[float, float]:
    """Newcombe's hybrid score interval for ``p_a - p_b`` (method 10).

    Built from the two Wilson intervals, so it behaves at 0% and 100% and with
    unequal sample sizes. Supplementary information only: the verdict in
    ``compare`` stays on the more conservative non-overlap rule.
    """
    if a_total == 0 or b_total == 0:
        return (-1.0, 1.0)
    pa, pb = a_wins / a_total, b_wins / b_total
    la, ua = wilson_interval(a_wins, a_total, z)
    lb, ub = wilson_interval(b_wins, b_total, z)
    d = pa - pb
    lo = d - math.sqrt((pa - la) ** 2 + (ub - pb) ** 2)
    hi = d + math.sqrt((ua - pa) ** 2 + (pb - lb) ** 2)
    return (max(-1.0, lo), min(1.0, hi))


def compare(a: EvalReport, b: EvalReport) -> dict:
    """Compare two arms of an A/B test.

    ``separated`` is deliberately conservative: non-overlapping confidence
    intervals. It is a weaker claim than a proper test but it is hard to
    misread, and if the intervals do overlap then more games are needed rather
    than a cleverer statistic.

    Unequal sample sizes are fine -- each arm's interval reflects its own
    sample. Errored games are excluded from both arms (they are not losses),
    but are surfaced in ``warnings`` because errors that cluster in one arm can
    bias the comparison: a policy that crashes only when it is losing would
    look better than it is.
    """
    a_lo, a_hi = a.confidence_interval
    b_lo, b_hi = b.confidence_interval
    warnings = []
    for arm in (a, b):
        if arm.errors:
            warnings.append(
                f"{arm.label}: {arm.errors} errored game(s) excluded "
                f"({arm.errors / (arm.errors + arm.played):.0%} of attempts)"
            )
    if a.played == 0 or b.played == 0:
        empty = a.label if a.played == 0 else b.label
        verdict = f"inconclusive -- {empty} has no valid games"
        separated = False
    else:
        separated = a_lo > b_hi or b_lo > a_hi
        verdict = _verdict(a, b, a_lo, a_hi, b_lo, b_hi)
    d_lo, d_hi = difference_interval(a.wins, a.played, b.wins, b.played)
    return {
        "a": a.label,
        "b": b.label,
        "a_win_rate": a.win_rate,
        "b_win_rate": b.win_rate,
        "a_played": a.played,
        "b_played": b.played,
        "a_errors": a.errors,
        "b_errors": b.errors,
        "delta": a.win_rate - b.win_rate,
        "delta_ci_low": d_lo,
        "delta_ci_high": d_hi,
        "separated": separated,
        "verdict": verdict,
        "warnings": warnings,
    }


def _verdict(a, b, a_lo, a_hi, b_lo, b_hi) -> str:
    if a_lo > b_hi:
        return f"{a.label} is better"
    if b_lo > a_hi:
        return f"{b.label} is better"
    return "inconclusive -- confidence intervals overlap, play more games"


def write_report(path: str | Path, reports: list, extra: Optional[dict] = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reports": [r.to_dict() for r in reports],
        **(extra or {}),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


# ----------------------------------------------------------------------
# match running (requires StarCraft II)
# ----------------------------------------------------------------------


def _instrumented_bot(micro_mode: str, model_path: Optional[str]):
    """The ladder bot, plus bookkeeping the evaluation needs.

    burnysc2 catches an exception raised in ``on_start``, logs it and returns
    ``Result.Defeat`` -- an evaluation that only looked at the result would
    record a crash as an honest loss. The subclass records the exception so the
    game is classed as errored instead. It changes no game behaviour.
    """
    from bot.hybrid_bot import TerranHybridBot

    class EvalBot(TerranHybridBot):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.guard.strict = True  # a swallowed error would hide a bug from the results
            self.eval_exception: Optional[str] = None
            self.eval_started = False
            self.eval_result: Optional[str] = None

        async def on_start(self) -> None:
            try:
                await super().on_start()
            except Exception as exc:
                self.eval_exception = f"on_start raised {exc!r}"
                raise
            self.eval_started = True

        async def on_step(self, iteration: int) -> None:
            try:
                await super().on_step(iteration)
            except Exception as exc:
                self.eval_exception = f"on_step raised {exc!r}"
                raise

        async def on_end(self, result) -> None:
            # burnysc2 calls this with the final result *before* it saves the
            # replay; remembering it lets a failed save keep the outcome.
            self.eval_result = getattr(result, "name", None)
            await super().on_end(result)

    return EvalBot(micro_mode=micro_mode, model_path=model_path)


# aiohttp caps a websocket message at 4 MiB by default and burnysc2 does not
# raise it, so fetching the replay of a long, order-heavy game (the rl micro
# issues hundreds of thousands of orders) fails after the game has ended.
WS_MAX_MSG_SIZE = 256 * 1024 * 1024


@contextmanager
def larger_ws_messages(limit: int = WS_MAX_MSG_SIZE):
    """Raise aiohttp's websocket message cap for connections opened inside."""
    import aiohttp

    original = aiohttp.ClientSession.ws_connect

    def ws_connect(self, *args, **kwargs):
        kwargs.setdefault("max_msg_size", limit)
        return original(self, *args, **kwargs)

    aiohttp.ClientSession.ws_connect = ws_connect
    try:
        yield
    finally:
        aiohttp.ClientSession.ws_connect = original


def classify_outcome(
    *,
    requested_mode: str,
    outcome: Optional[str],
    bot_exception: Optional[str],
    bot_started: bool,
    final_mode: Optional[str],
    policy_loaded: bool,
) -> tuple[bool, Optional[str]]:
    """Decide ``(won, error)`` for a finished game. Pure, so it is unit-tested.

    Anything that makes the outcome untrustworthy as a sample of the requested
    arm is an error, never a loss.
    """
    if bot_exception:
        return False, bot_exception
    if outcome not in ("Victory", "Defeat", "Tie"):
        return False, f"game ended without a result ({outcome})"
    if not bot_started:
        return False, "bot on_start did not complete"
    if requested_mode == "rl":
        if not policy_loaded:
            return False, "rl requested but the policy did not load (bot fell back to scripted)"
        if final_mode != "rl":
            return False, "rl policy failed during the game and the bot switched to scripted"
    return outcome == "Victory", None


def play_match(
    map_name: str,
    difficulty: str,
    micro_mode: str,
    *,
    opponent_race: str = "Zerg",
    model_path: Optional[str] = None,
    save_replay_as: Optional[str] = None,
    random_seed: Optional[int] = None,
    game_time_limit: Optional[int] = None,
    ai_build: str = "Macro",
) -> MatchResult:
    """Play one game against the built-in AI and report the outcome."""
    from sc2 import maps
    from sc2.data import AIBuild, Difficulty, Race
    from sc2.main import run_game
    from sc2.player import Bot, Computer

    os.environ["MICRO_MODE"] = micro_mode
    opponent = f"{opponent_race}/{difficulty}"
    bot = _instrumented_bot(micro_mode, model_path)
    post_game_error = None
    try:
        with larger_ws_messages():
            result = run_game(
                maps.get(map_name),
                [
                    Bot(Race.Terran, bot),
                    Computer(Race[opponent_race], Difficulty[difficulty], ai_build=AIBuild[ai_build]),
                ],
                realtime=False,
                save_replay_as=save_replay_as,
                random_seed=random_seed,
                game_time_limit=game_time_limit,
            )
    except Exception as exc:
        recorded = getattr(bot, "eval_result", None)
        if recorded is None or getattr(bot, "eval_exception", None):
            # An errored game is recorded rather than raised so one crash does
            # not discard an otherwise complete evaluation batch. It is *not*
            # a loss.
            return MatchResult(
                opponent=opponent,
                micro_mode=micro_mode,
                won=False,
                game_seconds=_game_seconds(bot),
                error=getattr(bot, "eval_exception", None) or f"{type(exc).__name__}: {exc}",
                map_name=map_name,
            )
        # The game ended and the bot was told its result; only the post-game
        # steps (replay save, leave) failed. Excluding such games would drop
        # long games systematically, so keep the outcome and note the failure.
        outcome_name = recorded
        post_game_error = f"{type(exc).__name__}: {exc}"
    else:
        outcome = result[0] if isinstance(result, list) else result
        outcome_name = getattr(outcome, "name", None) if outcome is not None else None
    won, error = classify_outcome(
        requested_mode=micro_mode,
        outcome=outcome_name,
        bot_exception=bot.eval_exception,
        bot_started=bot.eval_started,
        final_mode=bot.micro_mode,
        policy_loaded=bot.policy is not None,
    )
    replay = (
        save_replay_as
        if save_replay_as and Path(save_replay_as).exists() and Path(save_replay_as).stat().st_size > 0
        else None
    )
    details = {
        "final_micro_mode": bot.micro_mode,
        "policy_loaded": bot.policy is not None,
        "policy_failures": getattr(bot, "_policy_failures", 0),
        "opening": getattr(bot, "opening_name", "standard"),
    }
    if post_game_error:
        details["post_game_error"] = post_game_error
    return MatchResult(
        opponent=opponent,
        micro_mode=micro_mode,
        won=won,
        game_seconds=_game_seconds(bot),
        error=error,
        result=outcome_name or "",
        map_name=map_name,
        replay=replay,
        details=details,
    )


def _game_seconds(bot) -> float:
    try:
        return float(bot.state.game_loop) / 22.4
    except Exception:
        return 0.0


def run_series(
    map_name: str,
    difficulty: str,
    micro_mode: str,
    games: int,
    **kwargs,
) -> EvalReport:
    """Sequential, in-process series. Prefer ``python -m evaluation.arena run``."""
    report = EvalReport(label=f"{micro_mode} vs {difficulty}")
    for i in range(games):
        result = play_match(map_name, difficulty, micro_mode, **kwargs)
        report.results.append(result)
        mark = "E" if result.error else ("W" if result.won else "L")
        print(f"  [{i + 1}/{games}] {mark}", flush=True)
    return report


def main(argv: Optional[list] = None) -> int:
    from evaluation.batch import main as batch_main

    return batch_main(argv)


if __name__ == "__main__":
    import sys

    sys.exit(main())
