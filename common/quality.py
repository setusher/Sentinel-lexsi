"""Rule-based quality filter for generated training rows.

CuratorKIT's grounding gate asks a model to grade the answers. A small model grades badly (it
copies the example text of the grading prompt), so every row must also pass these fixed rules.
They need no model, and give the same result every time.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from difflib import SequenceMatcher
from typing import Any

_STOP = {"a", "an", "and", "any", "are", "as", "at", "be", "been", "but", "by", "can", "could", "did", "do", "does", "for", "from", "had", "has", "have", "how", "if", "in", "into", "is", "it", "its", "may", "might", "must", "no", "not", "of", "on", "or", "other", "shall", "should", "so", "such", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "to", "under", "upon", "was", "were", "what", "when", "where", "which", "who", "whom", "why", "will", "with", "within", "would", "also", "each", "both", "all", "only", "about", "between", "during", "after", "before"}
_PLACEHOLDER = re.compile(
    r"\.\.\.\s*$|…\s*$|\b(high|low|lower)[- ]quality (response|answer)|"
    r"\b(thorough|shallower) response\b|citing specific (passage )?details|omits? key specifics|"
    r"\b(question|answer) here\b|<(question|answer|number)>|\bas an ai\b|degradation[_ ]pattern|\[(your|insert)", re.IGNORECASE)
MIN_WORDS_ANSWER = 5
MIN_WORDS_QUESTION = 5
MIN_OVERLAP = 0.7
MAX_REJECTED_DETAIL = 0.6
MAX_PAIR_SIMILARITY = 0.9
_VAGUE_QUESTION = re.compile(
    r"^what is the (main |primary |overall )?(purpose|topic|subject|meaning) of (the|this) "
    r"(agreement|contract|passage|text|clause|section|provision|document)\b", re.IGNORECASE)


# "What does X mean?" invites outside knowledge unless the clause itself defines X.
_DEFINITION_QUESTION = re.compile(
    r"^(what (does|do|is meant by)\b.*\b(mean|refer to|signify)|what is meant by|"
    r"what constitutes|how many)\b", re.IGNORECASE)
_NUMBER_WORDS = ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "fifteen", "twenty", "thirty", "sixty", "ninety", "hundred"]


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _stem(word: str) -> str:
    for suffix in ("ations", "ation", "ing", "ies", "ied", "ed", "es", "s", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def overlap(answer: str, source: str, question: str = "") -> float:
    """Share of the answer's content words that appear in the clause (or the question)."""
    content = [_stem(w) for w in _words(answer) if w not in _STOP and len(w) > 2]
    if not content:
        return 0.0
    known = {_stem(w) for w in _words(source + " " + question)}
    return sum(w in known for w in content) / len(content)


def unsupported_numbers(answer: str, source: str) -> list[str]:
    """Numbers (digits or words) the answer uses but the clause does not."""
    known = set(re.findall(r"\d+", source)) | set(_words(source))
    used = re.findall(r"\d+", answer) + [w for w in _words(answer) if w in _NUMBER_WORDS]
    return [n for n in used if n not in known]


def detail(answer: str, source: str) -> int:
    """How many different content words of the clause the answer uses."""
    known = {_stem(w) for w in _words(source) if w not in _STOP and len(w) > 2}
    return len({_stem(w) for w in _words(answer)} & known)


def text_problem(text: str, min_words: int) -> str | None:
    if len(_words(text)) < min_words:
        return "too_short"
    if _PLACEHOLDER.search(text.strip()):
        return "placeholder_text"
    return None


def sft_problem(row: dict[str, Any]) -> str | None:
    """Why an SFT row should be dropped, or None if it is fine."""
    question, source, answer = row["instruction"], row.get("input", ""), row["output"]
    if (why := text_problem(question, MIN_WORDS_QUESTION)):
        return f"question_{why}"
    if _VAGUE_QUESTION.match(question.strip()):
        return "question_too_vague"
    if _DEFINITION_QUESTION.search(question.strip()):
        return "question_needs_outside_knowledge"
    if (why := text_problem(answer, MIN_WORDS_ANSWER)):
        return f"answer_{why}"
    if not source.strip():
        return "no_source_clause"
    if unsupported_numbers(answer, source):
        return "number_not_in_clause"
    if overlap(answer, source, question) < MIN_OVERLAP:
        return "answer_not_in_clause"
    return None


def dpo_problem(row: dict[str, Any], source: str, question: str = "") -> str | None:
    """Why a DPO pair should be dropped, or None. ``source`` is the clause behind the prompt."""
    chosen, rejected = row["chosen"], row["rejected"]
    if (why := text_problem(chosen, MIN_WORDS_ANSWER)):
        return f"chosen_{why}"
    if (why := text_problem(rejected, MIN_WORDS_ANSWER)):
        return f"rejected_{why}"
    if not source.strip():
        return "no_source_clause"
    if unsupported_numbers(chosen, source):
        return "chosen_number_not_in_clause"
    if overlap(chosen, source, question) < MIN_OVERLAP:
        return "chosen_not_in_clause"
    a, b = " ".join(_words(chosen)), " ".join(_words(rejected))
    if SequenceMatcher(None, a, b, autojunk=False).ratio() > MAX_PAIR_SIMILARITY:
        return "pair_nearly_identical"
    if detail(rejected, source) > MAX_REJECTED_DETAIL * detail(chosen, source):
        return "rejected_not_worse"
    return None


def changed_by_privacy_filter(rows: Iterable[dict[str, Any]], originals: Iterable[str]
                              ) -> tuple[list[dict[str, Any]], int]:
    """Drop rows whose clause was altered by the privacy filter.

    It mistakes contract roles ("the Borrower") for people and swaps in invented names (P-28), so an
    altered clause is either private or damaged; neither belongs in the dataset.
    """
    known = {" ".join(_words(t)) for t in originals}
    rows = list(rows)
    kept = [r for r in rows if " ".join(_words(r["input"])) in known]
    return kept, len(rows) - len(kept)


def keep(rows: Iterable[dict[str, Any]], problem) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Split rows into the kept ones and a count of why the others were dropped."""
    kept, reasons, seen = [], Counter(), set()
    for row in rows:
        why = problem(row)
        key = " ".join(_words(row.get("instruction") or row.get("prompt") or ""))
        key += "|" + " ".join(_words(row.get("input", "")))[:200]
        if why is None and key in seen:
            why = "duplicate_question"
        if why is None:
            seen.add(key)
            kept.append(row)
        else:
            reasons[why] += 1
    return kept, dict(reasons)


def dpo_prompt(question: str, clause: str) -> str:
    """The prompt a DPO row trains on: CuratorKIT's exporter drops the clause (P-27)."""
    return f"{question}\n\n{clause}"


def attach_clauses(dpo_rows: Iterable[dict[str, Any]], sft_rows: Iterable[dict[str, Any]]
                   ) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Join DPO rows back to their clause by question, filter them, and rebuild the prompt."""
    clauses: dict[str, set[str]] = {}
    for r in sft_rows:
        clauses.setdefault(" ".join(_words(r["instruction"])), set()).add(r["input"])

    def source_of(row: dict[str, Any]) -> str:
        found = clauses.get(" ".join(_words(row["prompt"])), set())
        return next(iter(found)) if len(found) == 1 else ""  # unknown/ambiguous -> dropped

    kept, reasons = keep(dpo_rows, lambda r: dpo_problem(r, source_of(r), r["prompt"]))
    out = [{"prompt": dpo_prompt(r["prompt"], source_of(r)), "chosen": r["chosen"],
            "rejected": r["rejected"]} for r in kept]
    return out, reasons
