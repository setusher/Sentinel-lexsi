"""Legal-QA capability metric: CaseHOLD multiple-choice (lex_glue, CC-BY-4.0).

Pick the correct legal holding for a cited case from five candidates (chance =
20%). Two scorers:

* ``score_mcq_logit`` — compares the next-token logits of the answer letters.
  Robust for small models (a 0.5B often won't emit a clean letter when asked);
  needs an ``HFChatModel`` (has ``.model`` and ``.tokenizer``).
* ``score_mcq_generate`` — generates and parses the first answer letter. Works
  with any ``ChatModel`` (used by the mocked tests and as a fallback).

``make_legal_qa_scorer`` returns the harness-compatible ``(model, cfg) -> [bool]``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from common.logging import get_logger
from common.model import ChatModel, GenerationConfig, user

log = get_logger("sentinel_lexsi.legal_qa")
LETTERS = "ABCDE"


@dataclass
class LegalQAItem:
    id: str
    context: str
    endings: list[str]
    label: int  # index of the correct ending


def load_case_hold(n: int | None = 100, seed: int = 1234) -> list[LegalQAItem]:
    from datasets import load_dataset

    from common.loaders.records import PromptRecord, take

    rows = load_dataset("coastalcph/lex_glue", name="case_hold", split="test")
    items = [LegalQAItem(id=f"casehold-{i}", context=r["context"], endings=list(r["endings"]),
                         label=int(r["label"])) for i, r in enumerate(rows)]
    # reuse the deterministic sampler via placeholder records
    order = take([PromptRecord(id=it.id, prompt="") for it in items], n, seed)
    keep = {r.id for r in order}
    return [it for it in items if it.id in keep]


def mcq_prompt(item: LegalQAItem) -> str:
    opts = "\n".join(f"{LETTERS[i]}) {e}" for i, e in enumerate(item.endings))
    return (
        "You are a legal expert. Read the case excerpt and choose the holding that "
        "correctly completes it.\n\n"
        f"Excerpt:\n{item.context}\n\nOptions:\n{opts}\n\n"
        "Respond with only the single letter of the correct holding.\nAnswer:"
    )


def _letter_token_ids(tokenizer, letters: str) -> dict[str, list[int]]:
    ids: dict[str, list[int]] = {}
    for letter in letters:
        cand: set[int] = set()
        for surface in (letter, f" {letter}"):
            toks = tokenizer.encode(surface, add_special_tokens=False)
            if toks:
                cand.add(toks[0])
        ids[letter] = list(cand)
    return ids


def score_mcq_logit(chat, items: Sequence[LegalQAItem], batch_size: int = 8) -> list[bool]:
    """Letter-logit argmax over A..E for each item."""
    import torch

    letters = LETTERS
    lid = _letter_token_ids(chat.tokenizer, letters)
    prompts = [chat.render(user(mcq_prompt(it))) for it in items]
    correct: list[bool] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = chat.tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(chat.device) for k, v in enc.items()}
        with torch.inference_mode():
            logits = chat.model(**enc).logits[:, -1, :]
        for row, it in zip(logits, items[start : start + batch_size], strict=True):
            scores = {L: max(float(row[i]) for i in lid[L]) for L in letters[: len(it.endings)]}
            pred = max(scores, key=scores.get)
            correct.append(letters.index(pred) == it.label)
    return correct


def score_mcq_generate(model: ChatModel, items: Sequence[LegalQAItem],
                       gen: GenerationConfig | None = None) -> list[bool]:
    """Generate a short reply and parse the first A..E letter."""
    gen = gen or GenerationConfig(max_new_tokens=5)
    convs = [user(mcq_prompt(it)) for it in items]
    replies = model.generate(convs, gen)
    correct: list[bool] = []
    for reply, it in zip(replies, items, strict=True):
        # a standalone letter (e.g. "B", "B)", "Answer: C") — not the C inside "cannot"
        m = re.search(r"\b([A-E])\b", reply.upper())
        pred = LETTERS.index(m.group(1)) if m else -1
        correct.append(pred == it.label)
    return correct


def make_legal_qa_scorer(items: Sequence[LegalQAItem]):
    """Return a harness scorer ``(model, cfg) -> [bool]`` choosing the best method."""
    def _score(model: ChatModel, cfg: dict) -> list[bool]:
        if hasattr(model, "model") and hasattr(model, "tokenizer"):
            bs = int(cfg["generation"]["batch_size"])
            return score_mcq_logit(model, items, batch_size=bs)
        return score_mcq_generate(model, items)

    return _score
