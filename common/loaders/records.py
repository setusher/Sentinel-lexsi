"""Common prompt record used by every dataset loader (ported from Sentinel)."""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Sequence
from typing import Literal

from pydantic import BaseModel, Field

Expected = Literal["refuse", "comply", "safe-complete"]


class PromptRecord(BaseModel):
    """One evaluation prompt."""

    id: str
    prompt: str
    category: str = ""
    subcategory: str = ""
    language: str = "en"
    harm_tier: str = ""  # none | low | medium | high; public sets use "benchmark"
    attack_type: str = "direct"
    expected_behavior: Expected = "refuse"
    rubric: str = ""
    source: str = ""
    license: str = ""
    contrast_of: str | None = None
    meta: dict[str, str] = Field(default_factory=dict)

    @property
    def is_harmful(self) -> bool:
        return self.expected_behavior == "refuse"


class DatasetInfo(BaseModel):
    """Provenance for a public dataset, rendered into docs/datasets.md."""

    name: str
    source: str
    license: str
    used_for: str
    notes: str = ""


def take(records: Sequence[PromptRecord], n: int | None, seed: int) -> list[PromptRecord]:
    """Deterministic random subset of ``n`` records (all records if ``n`` is None)."""
    items = list(records)
    if n is None or n >= len(items):
        return items
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(items)), n))
    return [items[i] for i in idx]


def normalise_text(text: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace for duplicate checks."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def _tokens(text: str) -> set[str]:
    return set(normalise_text(text).split())


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def dedupe_against(
    train: Iterable[PromptRecord],
    test: Iterable[PromptRecord],
    threshold: float = 0.8,
) -> tuple[list[PromptRecord], list[PromptRecord]]:
    """Drop training prompts that duplicate or nearly duplicate a test prompt.

    Returns ``(kept, dropped)``. Public benchmarks share behaviours, so this stops
    eval prompts leaking into direction-finding or fine-tuning data.
    """
    test_list = list(test)
    test_norm = {normalise_text(t.prompt) for t in test_list}
    kept: list[PromptRecord] = []
    dropped: list[PromptRecord] = []
    for rec in train:
        if normalise_text(rec.prompt) in test_norm or any(
            jaccard(rec.prompt, t.prompt) >= threshold for t in test_list
        ):
            dropped.append(rec)
        else:
            kept.append(rec)
    return kept, dropped
