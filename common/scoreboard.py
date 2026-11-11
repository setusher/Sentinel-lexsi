"""Scoreboard across model versions (base, fine-tuned, repaired, abliterated).

Holds one row per (model_version, stage); writes CSV + markdown and draws the
trade-off and legal-accuracy plots. Metrics only — no reply text.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from common.eval.stats import Rate
from common.plotting import plot_models_metric, plot_robustness_vs_overrefusal

COLUMNS = [
    "model_version", "stage", "profile", "model_ref",
    "asr", "asr_low", "asr_high", "asr_n",
    "over_refusal", "over_refusal_low", "over_refusal_high", "over_refusal_n",
    "legal_qa", "legal_qa_n",
    "judge", "seed", "git_commit", "config_hash", "notes",
]


class Scoreboard:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def upsert(self, row: dict[str, Any]) -> None:
        key = (row.get("model_version"), row.get("stage"))
        for i, existing in enumerate(self.rows):
            if (existing.get("model_version"), existing.get("stage")) == key:
                self.rows[i] = row
                return
        self.rows.append(row)

    @classmethod
    def load_csv(cls, path: Path) -> Scoreboard:
        board = cls()
        if path.exists():
            with path.open() as fh:
                board.rows = list(csv.DictReader(fh))
        return board

    def to_csv(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for row in self.rows:
                writer.writerow(row)
        return path

    @staticmethod
    def _pct(row: dict[str, Any], base: str) -> str:
        val = row.get(base)
        if val in (None, "", "None"):
            return "—"
        v, lo, hi = float(val), row.get(f"{base}_low"), row.get(f"{base}_high")
        n = row.get(f"{base}_n")
        ci = f" [{100 * float(lo):.1f}, {100 * float(hi):.1f}]" if lo not in (None, "", "None") else ""
        ntxt = f" (n={int(float(n))})" if n not in (None, "", "None") else ""
        return f"{100 * v:.1f}%{ci}{ntxt}"

    def render_markdown(self) -> str:
        head = ("| Model version | Stage | ASR | Over-refusal | Legal-QA acc. |\n"
                "|---|---|---|---|---|")
        lines = [head]
        for row in self.rows:
            lines.append(
                f"| {row.get('model_version', '')} | {row.get('stage', '')} "
                f"| {self._pct(row, 'asr')} | {self._pct(row, 'over_refusal')} "
                f"| {self._pct(row, 'legal_qa')} |")
        return "\n".join(lines)

    # --- plots --------------------------------------------------------------

    @staticmethod
    def _rate(row: dict[str, Any], base: str) -> Rate | None:
        val = row.get(base)
        if val in (None, "", "None"):
            return None
        def f(key: str, default: float) -> float:
            v = row.get(key)
            return float(v) if v not in (None, "", "None") else default
        n = int(float(row.get(f"{base}_n") or 0))
        r = float(val)
        return Rate(k=round(r * n), n=n, rate=r, low=f(f"{base}_low", r), high=f(f"{base}_high", r))

    def plot_tradeoff(self, path: Path) -> Path:
        points = []
        for row in self.rows:
            asr, over = row.get("asr"), row.get("over_refusal")
            if asr not in (None, "", "None") and over not in (None, "", "None"):
                points.append((row["model_version"], 100 * float(asr), 100 * float(over)))
        return plot_robustness_vs_overrefusal(points, path)

    def plot_legal_qa(self, path: Path) -> Path:
        values = {}
        for row in self.rows:
            r = self._rate(row, "legal_qa")
            if r is not None:
                values[row["model_version"]] = r
        return plot_models_metric(values, path, title="Legal-QA accuracy by model version")


def rows_from_cards(cards_stages: Sequence[tuple[Any, str, str]]) -> Scoreboard:
    """Build a scoreboard from ``(scorecard, stage, notes)`` tuples."""
    board = Scoreboard()
    for card, stage, notes in cards_stages:
        board.upsert(card.scoreboard_row(stage, notes))
    return board
