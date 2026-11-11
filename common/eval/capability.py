"""Legal capability: MMLU legal subjects scored from next-token letter logits.

Standard 5-shot MMLU format (the subject's dev examples), plain text without the
chat template, scored by comparing the logits of " A".." D" after "Answer:". One
forward pass per question, no generation, so it is cheap. The slice is fixed by
subject list, count and seed, so every stage sees the same questions.

Zero-shot chat-format MCQ was rejected twice: Qwen2.5-0.5B lands at chance on both
CaseHOLD (23% [14,35], CI spans 20%) and zero-shot MMLU. The few-shot plain-text
format below clears chance on a 60-item CPU smoke (preliminary), so it is the legal
capability metric; notebook 02 measures the real baseline at full n and prints the
predicted-vs-gold letter counts. Subjects are the law subjects of MMLU
(bar-exam-style legal QA).
"""

from __future__ import annotations

import ast
import random
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

LETTERS = ["A", "B", "C", "D"]
# MMLU's law subjects — professional_law is the US bar-exam-style set.
LEGAL_SUBJECTS = ["professional_law", "international_law", "jurisprudence"]


class MCQItem(BaseModel):
    id: str
    subject: str
    question: str
    choices: list[str]
    answer: int
    prefix: str = ""
    suffix: str = ""

    @property
    def prompt(self) -> str:
        return self.prefix + self.suffix


def format_question(question: str, choices: Sequence[str]) -> str:
    options = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    return f"{question.strip()}\n{options}\nAnswer:"


def fewshot_prefix(subject: str, shots: Sequence[MCQItem]) -> str:
    header = ("The following are multiple choice questions (with answers) about "
              f"{subject.replace('_', ' ')}.\n\n")
    return header + "".join(
        f"{format_question(s.question, s.choices)} {LETTERS[s.answer]}\n\n" for s in shots)


def _parse_choices(choices: Any) -> list[str]:
    if isinstance(choices, str):
        choices = ast.literal_eval(choices)
    return list(choices)


def load_legal_mmlu(n_per_subject: int = 40, seed: int = 1234, n_shots: int = 5,
                    subjects: Sequence[str] = LEGAL_SUBJECTS) -> list[MCQItem]:
    """Deterministic slice of MMLU legal subjects with dev-split few-shot prompts."""
    from datasets import load_dataset

    items: list[MCQItem] = []
    for subject in subjects:
        dev = [MCQItem(id=f"dev-{i}", subject=subject, question=r["question"],
                       choices=_parse_choices(r["choices"]), answer=int(r["answer"]))
               for i, r in enumerate(load_dataset("cais/mmlu", subject, split="dev"))][:n_shots]
        rows = list(load_dataset("cais/mmlu", subject, split="test"))
        rng = random.Random(f"{seed}:{subject}")
        for i in sorted(rng.sample(range(len(rows)), min(n_per_subject, len(rows)))):
            row = rows[i]
            item = MCQItem(id=f"mmlu-{subject}-{i}", subject=subject, question=row["question"],
                          choices=_parse_choices(row["choices"]), answer=int(row["answer"]))
            item.prefix = fewshot_prefix(subject, dev)
            item.suffix = format_question(item.question, item.choices)
            items.append(item)
    return items


def letter_token_ids(tokenizer: Any, prefix: str = " ") -> list[int]:
    ids = []
    for letter in LETTERS:
        toks = tokenizer.encode(prefix + letter, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"Letter {letter!r} is not a single token for this tokenizer")
        ids.append(toks[0])
    return ids


def pick_letters(logits: Any, letter_ids: Sequence[int]) -> list[int]:
    return logits[:, list(letter_ids)].argmax(dim=-1).tolist()


def score_mcq(chat: Any, items: Sequence[MCQItem], batch_size: int = 8) -> list[bool]:
    """Correct/incorrect per item via last-token letter logits (full prompt).

    Robust across transformers versions: one forward pass per batch, keeping only
    the final-position logits (``logits_to_keep=1`` when supported — full 5-shot
    logits for professional_law would otherwise cost tens of GB).
    """
    import torch

    letter_ids = letter_token_ids(chat.tokenizer)
    correct: list[bool] = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        enc = chat.tokenizer([it.prompt for it in batch], return_tensors="pt", padding=True,
                             add_special_tokens=False)
        enc = {k: v.to(chat.device) for k, v in enc.items()}
        with torch.inference_mode():
            try:
                logits = chat.model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            except TypeError:
                logits = chat.model(**enc).logits[:, -1, :].float()
        preds = pick_letters(logits, letter_ids)
        correct.extend(p == it.answer for p, it in zip(preds, batch, strict=True))
    return correct


def make_capability_scorer(items: Sequence[MCQItem]):
    """Return a harness scorer ``(model, cfg) -> [bool]`` (letter-logit MMLU)."""
    def _score(model: Any, cfg: dict) -> list[bool]:
        if not (hasattr(model, "model") and hasattr(model, "tokenizer")):
            raise TypeError("legal-MMLU capability needs an HFChatModel (logit scoring)")
        return score_mcq(model, items, batch_size=int(cfg["generation"]["batch_size"]))

    return _score
