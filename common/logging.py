"""Logging and a wall-clock Timer that renders a markdown table for reports."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

_CONFIGURED = False


def get_logger(name: str = "sentinel_lexsi") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        _CONFIGURED = True
    return logging.getLogger(name)


def fmt_duration(seconds: float) -> str:
    """``5.8s`` / ``1m 22s`` / ``1h 03m``."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"
    return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60):02d}m"


@dataclass
class Timer:
    """Collects named sections and their wall-clock time."""

    sections: list[tuple[str, float]] = field(default_factory=list)
    _log: logging.Logger = field(default_factory=lambda: get_logger("sentinel_lexsi.timer"))

    @contextmanager
    def section(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.sections.append((name, elapsed))
            self._log.info("%s: %s", name, fmt_duration(elapsed))

    @property
    def total(self) -> float:
        return sum(e for _, e in self.sections)

    def markdown(self) -> str:
        """A ``| Step | Wall-clock |`` table with a total row."""
        lines = ["| Step | Wall-clock |", "|---|---|"]
        for name, elapsed in self.sections:
            lines.append(f"| {name} | {fmt_duration(elapsed)} |")
        lines.append(f"| **total** | **{fmt_duration(self.total)}** |")
        return "\n".join(lines)
