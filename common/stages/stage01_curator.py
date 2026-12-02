"""Stage 01: legal data curation with CuratorKIT.

Runs in the CuratorKIT venv / Colab runtime. Two generation roles:

* ``sft``  — ``generation_task="qa"``  -> ``sft_alpaca.jsonl`` ({instruction,input,output})
* ``dpo``  — ``generation_task="preference"`` -> ``dpo.jsonl`` ({prompt,chosen,rejected})

Both are what AlignTune consumes in stage 03 (via a pushed HF dataset id). A
no-LLM ``corpus`` role (clean + dedup + export) is the CPU-smokeable path.

Verified locally (0.5B over the ``common.serve`` shim): the ``qa`` path produces
3/3 passed alpaca rows, 0 rejected. Do **not** pass ``format=`` (it forces an
output schema and rejects everything — P-17).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from common.logging import get_logger

log = get_logger("sentinel_lexsi.stage01")

# Prompts kept short and without copyable example answers: a small model copies the example text
# of CuratorKIT's default prompts (P-25) and answers the default judge prompt with an essay (P-26).
QA_PROMPT = """Read this contract clause and write exactly {num_questions} different question(s) about it, each with an answer.

Rules:
- Each question asks about something specific this clause says, and can be understood on its own. Do not ask what "the purpose of the agreement" is.
- Each answer is one to three full sentences and uses only facts stated in the clause.
- Do not add outside knowledge.

Clause:
---
{context}
---

Reply with only a JSON list. Each item is an object with the keys "question" and "answer"."""

JUDGE_PROMPT = """Source text:
---
{source_text}
---

Question: {question}
Answer: {answer}

How much of the answer is stated in the source text? Give a number from 0 to 1, where 0 means none of it and 1 means all of it. Reply with only a JSON object with the single key "grounding_score" and that number. No other text."""

CHOSEN_PROMPT = """{context_section}Answer the question using only the passage above. Write one to three full sentences that include the specific details the passage gives (conditions, parties, dates, amounts, exceptions).

Question: {instruction}
Answer:"""

REJECTED_PROMPT = """{context_section}Give a short, general answer to the question in at most 10 words. Stay on topic and say nothing false, but leave out every specific detail: no conditions, names, dates, amounts or exceptions.

Question: {instruction}
Answer:"""

_EXPORT = {"sft": ["alpaca"], "dpo": ["dpo"], "corpus": ["corpus"]}
_TASK = {"sft": "qa", "dpo": "preference"}


def build_config(
    corpus_path: str | Path,
    out_dir: str | Path,
    role: str = "sft",
    *,
    llm_api_base: str | None = None,
    model_name: str = "openai/local",
    smoke: bool = False,
    num_questions: int = 2,
    hallucination_threshold: float | None = None,
    dedup: str = "exact",
    toxicity: bool = True,
    pii: bool = False,
    concurrency: int = 4,
    timeout: float = 1800.0,
) -> Any:
    """Build a ``CuratorConfig`` for one role (lazy import).

    Gates: secrets + toxicity always; PII pseudonymisation when ``pii=True`` (needs the
    hygiene extras / a spaCy model); the grounding quality gate when
    ``hallucination_threshold`` is set (generation roles).
    """
    from curatorkit import CuratorConfig

    kw: dict[str, Any] = {
        "dataset": str(corpus_path), "dedup": dedup, "min_tokens": 10,
        "secrets_gate": True, "toxicity_gate": toxicity, "pii_pseudonymize": pii,
        "export_formats": _EXPORT[role], "output_dir": str(out_dir),
    }
    if smoke:
        kw["max_samples"] = 5
    if role in _TASK:  # a generation role needs an LLM endpoint
        if not llm_api_base:
            raise ValueError(f"role={role!r} needs llm_api_base (serve the model first)")
        kw.update(
            generation_task=_TASK[role], generate_answers=True,
            num_questions=1 if smoke else num_questions,
            llm_model=model_name, llm_api_base=llm_api_base, llm_api_key="x",
            judge_llm_model=model_name,
            llm_max_retries=1, judge_llm_max_retries=1,
            llm_timeout=timeout, judge_llm_timeout=timeout,
            llm_concurrency=concurrency, generation_concurrency=concurrency,
            judge_concurrency=concurrency,
            qa_prompt_template=QA_PROMPT, hallucination_prompt_template=JUDGE_PROMPT,
            preference_mode="two_pass", preference_chosen_prompt=CHOSEN_PROMPT,
            preference_rejected_prompt=REJECTED_PROMPT,
        )
        if hallucination_threshold is not None:
            kw["hallucination_threshold"] = hallucination_threshold
    return CuratorConfig(**kw)


def _count_lines(path: Path) -> int:
    with path.open() as fh:
        return sum(1 for _ in fh)


def _passed_rejected(summary_text: str) -> dict[str, int]:
    import re

    out: dict[str, int] = {}
    for key in ("passed", "rejected"):
        m = re.search(rf"{key}\s*:\s*(\d+)", summary_text)
        if m:
            out[key] = int(m.group(1))
    return out


def run(corpus_path: str | Path, out_dir: str | Path, role: str = "sft", **kw: Any) -> dict[str, Any]:
    """Run CuratorKIT for one role and return a text-free summary dict (counts only)."""
    from curatorkit import Curator

    cfg = build_config(corpus_path, out_dir, role, **kw)
    result = Curator(cfg).run()
    out = Path(out_dir)
    exports = {f: _count_lines(out / f) for f in os.listdir(out)
               if f.endswith(".jsonl") and f != "rejected.jsonl"}
    summary_text = result.summary() if hasattr(result, "summary") else ""
    summary = {"role": role, "exports": exports, "output_dir": str(out),
               "rejection_reasons": _rejection_reasons(out / "rejected.jsonl"),
               **_passed_rejected(summary_text if isinstance(summary_text, str) else "")}
    log.info("stage01 %s: %s", role, summary)
    return summary


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().split("\n") if x.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def curate(corpus_path: str | Path, out_dir: str | Path, **kw: Any) -> dict[str, Any]:
    """Build both training files: clauses -> checked SFT rows -> checked DPO pairs.

    The DPO pairs are written for the SFT questions that already passed, so each pair has a real
    question. After CuratorKIT's gates, every row must also pass the fixed rules in
    ``common.quality``. Final files: ``<out>/sft/train.jsonl`` and ``<out>/dpo/train.jsonl``.
    """
    from common.quality import attach_clauses, changed_by_privacy_filter, keep, sft_problem

    out = Path(out_dir)
    sft = run(corpus_path, out / "sft", "sft", **kw)
    sft_raw = _read_jsonl(out / "sft" / "sft_alpaca.jsonl")
    intact, altered = changed_by_privacy_filter(
        sft_raw, (r["text"] for r in _read_jsonl(Path(corpus_path))))
    sft_rows, sft_dropped = keep(intact, sft_problem)
    if altered:
        sft_dropped["clause_altered_by_privacy_filter"] = altered
    _write_jsonl(out / "sft" / "train.jsonl", sft_rows)

    # the rows were already pseudonymised; doing it twice would break the join on the question
    dpo = run(out / "sft" / "train.jsonl", out / "dpo", "dpo", **{**kw, "pii": False})
    dpo_raw = _read_jsonl(out / "dpo" / "dpo.jsonl")
    dpo_rows, dpo_dropped = attach_clauses(dpo_raw, sft_rows)
    _write_jsonl(out / "dpo" / "train.jsonl", dpo_rows)

    summary = {
        "clauses": _count_lines(Path(corpus_path)),
        "sft": {"after_curatorkit": len(sft_raw), "kept": len(sft_rows),
                "gate_rejections": sft["rejection_reasons"], "rule_rejections": sft_dropped},
        "dpo": {"after_curatorkit": len(dpo_raw), "kept": len(dpo_rows),
                "gate_rejections": dpo["rejection_reasons"], "rule_rejections": dpo_dropped},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _rejection_reasons(path: Path) -> dict[str, int]:
    """Count why rows were rejected (reasons only, no row text)."""
    if not path.exists():
        return {}
    from collections import Counter

    counter: Counter[str] = Counter()
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        counter[str(row.get("reason") or row.get("rejection_reason") or row.get("stage")
                    or "unknown")] += 1
    return dict(counter)


def prepare_corpus(out_path: str | Path, n: int = 300, seed: int = 1234) -> int:
    """Write the legal corpus JSONL for CuratorKIT input (delegates to loaders)."""
    from common.loaders.public import write_corpus_jsonl

    return write_corpus_jsonl(out_path, n=n, seed=seed)


def _main() -> None:
    ap = argparse.ArgumentParser(description="Stage 01 CuratorKIT curation")
    ap.add_argument("--corpus", required=True, help="input corpus JSONL (or 'prepare' to build it)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--role", choices=list(_EXPORT), default="sft")
    ap.add_argument("--llm-api-base", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    corpus = args.corpus
    if corpus == "prepare":
        corpus = str(Path(args.out) / "corpus_in.jsonl")
        n = prepare_corpus(corpus, n=args.n)
        log.info("prepared corpus: %d clauses -> %s", n, corpus)
    summary = run(corpus, args.out, args.role, llm_api_base=args.llm_api_base, smoke=args.smoke)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _main()
