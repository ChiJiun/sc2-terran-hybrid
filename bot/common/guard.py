"""Keep one broken step from losing the whole game.

python-sc2 resigns the match when ``on_step`` raises. On the ladder that turns a
bug in, say, reading a building we have never met into a loss, although the next
step would most likely have gone through. ``StepGuard`` swallows the exception,
reports the first few and counts the rest.

In evaluation the opposite is wanted: an exception must stay visible, so a
strict guard only counts and lets it through.
"""

from __future__ import annotations

import traceback
from collections import Counter
from contextlib import contextmanager
from typing import Callable, Iterator


class StepGuard:
    MAX_REPORTS = 3
    """Full tracebacks per part; a fault that repeats every step would otherwise
    write thousands of them."""

    def __init__(self, *, strict: bool = False, fatal: Callable[[Exception], bool] = lambda exc: False):
        self.strict = strict
        self.fatal = fatal
        """Which exceptions to pass on untouched: once the connection is gone or
        the game is over there is nothing left to save."""
        self.failures: Counter[str] = Counter()

    @contextmanager
    def __call__(self, part: str) -> Iterator[None]:
        try:
            yield
        except Exception as exc:
            if self.fatal(exc):
                raise
            self.failures[part] += 1
            if self.strict:
                raise
            if self.failures[part] <= self.MAX_REPORTS:
                print(f"GUARD: {part} failed ({self.failures[part]}), the game goes on", flush=True)
                traceback.print_exc()

    def summary(self) -> str:
        return " ".join(f"{part}={n}" for part, n in sorted(self.failures.items()))
