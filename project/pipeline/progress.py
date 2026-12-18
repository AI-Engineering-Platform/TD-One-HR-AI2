"""A 0-100% progress bar for long eval runs, printed to stderr.

An end-to-end run answers every question, then grades the answerable ones; both
steps count towards one bar. In a terminal the bar redraws on one line; when
stderr goes to a file (a background run) it prints a line every 10% instead.
"""

from __future__ import annotations

import functools
import sys
import time
from collections.abc import Callable
from typing import Any, TextIO


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


class Progress:
    """Count finished steps out of ``total`` and draw them as a bar."""

    def __init__(self, total: int, stream: TextIO | None = None, width: int = 30):
        self.total = max(total, 1)
        self.done = 0
        self.stream = stream if stream is not None else sys.stderr
        self.width = width
        self.live = bool(getattr(self.stream, "isatty", lambda: False)())
        self.started = time.monotonic()
        self._last_tenth = -1

    def line(self, label: str) -> str:
        share = self.done / self.total
        filled = round(share * self.width)
        elapsed = time.monotonic() - self.started
        text = (
            f"{label:<9} [{'#' * filled}{'.' * (self.width - filled)}] {share:4.0%}  "
            f"{self.done}/{self.total}  {_clock(elapsed)} elapsed"
        )
        if 0 < self.done < self.total:
            text += f", about {_clock(elapsed / self.done * (self.total - self.done))} left"
        return text

    def show(self, label: str, *, force: bool = False) -> None:
        tenth = self.done * 10 // self.total
        if self.live:
            self.stream.write("\r" + self.line(label))
        elif force or tenth > self._last_tenth:
            self.stream.write(self.line(label) + "\n")
        else:
            return
        self._last_tenth = tenth
        self.stream.flush()

    def step(self, label: str) -> None:
        self.done = min(self.done + 1, self.total)
        self.show(label)

    def finish(self, label: str = "Done") -> None:
        """Jump to 100% (rows that errored are never graded, so steps can fall short)."""
        self.done = self.total
        self.show(label, force=True)
        if self.live:
            self.stream.write("\n")
            self.stream.flush()

    def counting(self, fn: Callable[..., Any], label: str) -> Callable[..., Any]:
        """Wrap ``fn`` so each call, finished or failed, advances the bar one step."""

        @functools.wraps(fn)
        def counted(*args: Any, **kwargs: Any) -> Any:
            try:
                return fn(*args, **kwargs)
            finally:
                self.step(label)

        return counted
