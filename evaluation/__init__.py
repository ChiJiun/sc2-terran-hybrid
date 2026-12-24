"""Batch evaluation and A/B comparison. Not shipped in the ladder zip."""

from evaluation.arena import (
    EvalReport,
    MatchResult,
    compare,
    difference_interval,
    wilson_interval,
)

__all__ = ["EvalReport", "MatchResult", "compare", "difference_interval", "wilson_interval"]
