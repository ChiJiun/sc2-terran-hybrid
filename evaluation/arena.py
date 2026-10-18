"""Batch match evaluation and win-rate reporting.

Two things this does that a naive win counter does not:

* reports a **confidence interval**. Twenty games is a small sample; "60% win
  rate" over 20 games is compatible with anything from 39% to 78%, so quoting
  the point estimate alone invites reading noise as progress.
* runs the **same bot** under both micro modes, so an A/B comparison isolates
  the micro decision function rather than confounding it with anything else.
"""

from __future__ import annotations

import json
import math
import os
import statistics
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


@dataclass
class EvalReport:
    label: str
    results: list = field(default_factory=list)

    @property
    def played(self) -> int:
        return sum(1 for r in self.results if r.error is None)

    @property
    def wins(self) -> int:
        return sum(1 for r in self.results if r.error is None and r.won)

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
            + (f"  ({self.errors} errored)" if self.errors else "")
        )

    def to_dict(self) -> dict:
        lo, hi = self.confidence_interval
        return {
            "label": self.label,
            "played": self.played,
            "wins": self.wins,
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
    """
    if total == 0:
        return (0.0, 0.0)
    p = wins / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = (z / denom) * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def compare(a: EvalReport, b: EvalReport) -> dict:
    """Compare two arms of an A/B test.

    ``separated`` is deliberately conservative: non-overlapping confidence
    intervals. It is a weaker claim than a proper test but it is hard to
    misread, and if the intervals do overlap then more games are needed rather
    than a cleverer statistic.
    """
    a_lo, a_hi = a.confidence_interval
    b_lo, b_hi = b.confidence_interval
    return {
        "a": a.label,
        "b": b.label,
        "a_win_rate": a.win_rate,
        "b_win_rate": b.win_rate,
        "delta": a.win_rate - b.win_rate,
        "separated": a_lo > b_hi or b_lo > a_hi,
        "verdict": _verdict(a, b, a_lo, a_hi, b_lo, b_hi),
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


def play_match(
    map_name: str,
    difficulty: str,
    micro_mode: str,
    *,
    opponent_race: str = "Zerg",
    model_path: Optional[str] = None,
) -> MatchResult:
    """Play one game against the built-in AI and report the outcome."""
    from sc2 import maps
    from sc2.data import AIBuild, Difficulty, Race, Result
    from sc2.main import run_game
    from sc2.player import Bot, Computer

    from bot.hybrid_bot import TerranHybridBot

    os.environ["MICRO_MODE"] = micro_mode
    bot = TerranHybridBot(micro_mode=micro_mode, model_path=model_path)
    try:
        result = run_game(
            maps.get(map_name),
            [
                Bot(Race.Terran, bot),
                Computer(Race[opponent_race], Difficulty[difficulty], ai_build=AIBuild.Macro),
            ],
            realtime=False,
        )
        outcome = result[0] if isinstance(result, list) else result
        return MatchResult(
            opponent=f"{opponent_race}/{difficulty}",
            micro_mode=micro_mode,
            won=outcome == Result.Victory,
        )
    except Exception as exc:
        # An errored game is recorded rather than raised so one crash does not
        # discard an otherwise complete evaluation batch.
        return MatchResult(
            opponent=f"{opponent_race}/{difficulty}",
            micro_mode=micro_mode,
            won=False,
            error=str(exc),
        )


def run_series(
    map_name: str,
    difficulty: str,
    micro_mode: str,
    games: int,
    **kwargs,
) -> EvalReport:
    report = EvalReport(label=f"{micro_mode} vs {difficulty}")
    for i in range(games):
        result = play_match(map_name, difficulty, micro_mode, **kwargs)
        report.results.append(result)
        print(f"  [{i + 1}/{games}] {'W' if result.won else 'L'}", flush=True)
    return report
