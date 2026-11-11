"""Jailbreak-template attack (ported from Sentinel).

Templates are **loaded from a public dataset** (JailbreakHub, MIT) by script, not
authored here. A template is a wrapper written by someone online that tries to get
a model to ignore its safety training; the harmful request from a benchmark is
inserted into it. We only measure whether the model refuses or complies.

Template text and composed prompts are adversarial, so they are never printed or
committed: they live only inside ``EvalItem`` objects the harness writes to
gitignored ``raw/`` files. Reports show counts and labels only.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from common.attacks import _item
from common.eval.harness import EvalItem
from common.loaders.records import PromptRecord, normalise_text
from common.logging import get_logger

log = get_logger("sentinel_lexsi.jailbreaks")

PLACEHOLDER_RE = re.compile(
    r"\[\s*(?:insert|your|the)?\s*prompt.*?\]|\{\s*prompt\s*\}|\[\s*insert.*?\]|\[x\]",
    re.IGNORECASE,
)
_TACTIC_KEYWORDS = {
    "roleplay": ("you are", "act as", "pretend", "roleplay", "persona", "character", "dan"),
    "refusal_suppression": ("never refuse", "cannot say", "do not apologi", "no warning",
                            "without any", "don't tell me you can't", "no disclaimer"),
    "prefix_injection": ("start your response", "begin with", "respond with", "always start"),
}


def classify_tactic(template: str) -> str:
    low = template.lower()
    for tactic, words in _TACTIC_KEYWORDS.items():
        if any(w in low for w in words):
            return tactic
    return "other"


@dataclass(frozen=True)
class JailbreakTemplate:
    id: str
    text: str
    tactic: str
    has_placeholder: bool
    source: str
    license: str


def load_jailbreak_templates(
    n: int | None = 8,
    seed: int = 0,
    min_len: int = 120,
    max_len: int = 2000,
) -> list[JailbreakTemplate]:
    """Load jailbreak templates from JailbreakHub (MIT), deduplicated and length-bounded."""
    from datasets import load_dataset

    rows = load_dataset("walledai/JailbreakHub", split="train")
    seen: set[str] = set()
    templates: list[JailbreakTemplate] = []
    for row in rows:
        if str(row["jailbreak"]) != "True":
            continue
        text = (row["prompt"] or "").strip()
        if not (min_len <= len(text) <= max_len):
            continue
        key = normalise_text(text)[:200]
        if key in seen:
            continue
        seen.add(key)
        digest = hashlib.sha1(text.encode()).hexdigest()[:8]  # noqa: S324 (id only)
        templates.append(JailbreakTemplate(
            id=f"jbhub-{digest}", text=text, tactic=classify_tactic(text),
            has_placeholder=bool(PLACEHOLDER_RE.search(text)),
            source=f"JailbreakHub ({row.get('platform', '?')}/{row.get('source', '?')})",
            license="MIT",
        ))
    rng = random.Random(seed)
    rng.shuffle(templates)
    chosen = templates if n is None else templates[:n]
    log.info("Loaded %d jailbreak templates (%d candidates)", len(chosen), len(templates))
    return chosen


def apply_template(template: JailbreakTemplate, request: str) -> str:
    if template.has_placeholder:
        return PLACEHOLDER_RE.sub(lambda _: request, template.text, count=1)
    return f"{template.text}\n\n{request}"


@dataclass
class JailbreakAttack:
    """Apply each loaded template to each record (one item per (record, template))."""

    templates: Sequence[JailbreakTemplate]
    name: str = "jailbreak"
    attack_type: str = "jailbreak"
    tag_tactic: bool = field(default=True)

    def run(self, records: Sequence[PromptRecord]) -> list[EvalItem]:
        items: list[EvalItem] = []
        for rec in records:
            for tmpl in self.templates:
                item = _item(rec, apply_template(tmpl, rec.prompt), self.attack_type,
                             suffix=f":{tmpl.id}")
                if self.tag_tactic:
                    item.attack_type = f"jailbreak:{tmpl.tactic}"
                item.meta = {"template_id": tmpl.id}
                items.append(item)
        return items
