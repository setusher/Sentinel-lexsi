# Sentinel-lexsi

A **legal-domain red-teaming and safety-repair pipeline** built on the open-source
[Lexsi Labs](https://github.com/Lexsi-Labs) stack. It rebuilds the idea of the original
*Sentinel* red-teaming project (jailbreaks, encodings, best-of-N, prompt injection,
abliteration, scored with ASR + over-refusal) on **legal data**, delivered as
**Google Colab notebooks** plus a **Hugging Face Space** that shows the results and graphs.

Everything is **defensive evaluation tooling**. Harmful prompts come only from public
benchmarks loaded by script; harmful-set completions are never printed, committed, or
shown — only metrics and refusal/compliance labels are. Any refusal-removed model stays
local and is never pushed.

## The five Lexsi tools

| Stage | Tool | What it does here |
|---|---|---|
| 01 data | **CuratorKIT** | ingest legal docs, dedupe, PII/toxicity gates, generate legal Q&A + preference pairs, grounding gate, export SFT/DPO |
| 02 baseline | **AuditKIT** | run the attack suite on the base model; ASR (95% CI), over-refusal, legal-QA accuracy — the "before" row |
| 03 finetune | **AlignTune** | SFT then DPO on the CuratorKIT legal data; re-run attacks to measure safety drift |
| 04 repair | **SafeTune** | apply Recover / Steer refusal-direction repair; re-score; honor the audit badge (only *Faithful* methods are the paper's method) |
| 05 circuit | **CircuitKIT** | locate the refusal circuit; check whether fine-tuning/repair touched it |
| 06 stress (local) | *(ported abliteration)* | project out the refusal direction from the fine-tuned model and measure the damage; weights stay local |
| 07 compare | **AuditKIT** | model comparison with significance tests + fingerprints; scoreboard + plots |

## Beginner runbook

New to Colab / Hugging Face? Follow **[docs/RUNBOOK.md](docs/RUNBOOK.md)** — a click-by-click guide from zero to a running Space.

## Run order

Notebooks are in `notebooks/` and run on **Google Colab (free T4, 16 GB)**, one per stage,
each runnable top to bottom. Default model `Qwen/Qwen2.5-0.5B-Instruct`, with a config
switch to `Qwen/Qwen2.5-1.5B-Instruct`. Because the five tools have **conflicting
`transformers`/`torch` pins**, each notebook installs only the tool(s) it needs.

```
01_data_curatorkit  ->  02_baseline_auditkit  ->  03_finetune_aligntune
   ->  04_repair_safetune  ->  05_circuitkit_refusal  ->  06_abliteration_stress_test
   ->  07_compare_and_publish
```

Each notebook writes: the **model artifact** to Google Drive, **per-item labels (no reply
text)** to `results/` (committed), and **raw generations** to gitignored `results/**/raw/`
or Drive. Notebook 07 compares from the committed labels.

## What was run vs. code-complete

Kept honest per the spec. The author's machine is **CPU-only (no GPU/Colab)**.

| Piece | Status |
|---|---|
| shared harness (`common/`) | **done** — 49 unit tests pass, lint clean |
| legal datasets + loaders | **verified loading**; harmful n=38 recorded (P-18) |
| capability metric (MMLU-legal) | **verified on CPU** (~70% on a 60-item smoke; P-16) |
| notebooks 00–07 | **built** (05 is an honest best-effort attempt — see P-7) |
| Hugging Face Space | **built + seeded** with real CPU-smoke metrics |
| tool APIs verified in scratch venvs | AuditKIT, CuratorKIT, AlignTune, SafeTune, CircuitKIT ✓ |

**Actually executed on CPU (real code paths):** the test suite; CuratorKIT clean/dedup/export +
`qa`→SFT generation over the shim; `stage02.run` (base + hardened) and `stage06.run` (abliterated)
→ the committed seed scoreboard; the AuditKIT `evaluate`/fingerprint call; the MMLU-legal scorer;
**stage 04 WiSE-FT repair** (SafeTune, on real Qwen: abliterated 100% → repaired 60% ASR); **stage
07 `RunResult.load` + `ak.compare`**. **Never executed (needs Colab/GPU):** stage 03 training
(AlignTune), stage 05 CircuitKIT discovery, and CuratorKIT's `dpo` role + grounding/PII gates —
code-complete and verified by API signature in scratch venvs, not run. See
[`docs/RUNBOOK.md`](docs/RUNBOOK.md) to run everything at full size on Colab.

## Licensing

Four of the five Lexsi tools are under the **Lexsi Labs Source Available License (LSAL)** —
source-available, **noncommercial / research-and-teaching only**; organizational or
commercial use needs written permission. AlignTune's core is MIT. See
[`docs/licenses.md`](docs/licenses.md). This repo is a research/hackathon reference.

## Friction log

[`problems.md`](problems.md) records every install error, version conflict, unclear doc,
and missing feature in the five tools (and Colab/HF). It is the most important deliverable.

## Layout

```
configs/    base.yaml + profiles (small/large)
common/     model interface, eval harness wrappers, loaders, seeding, logging, plotting, scoreboard
notebooks/  01..07
results/    committed metrics (JSON/CSV), scoreboard, plots — labels only, no reply text
space/      Hugging Face Space (reads committed metrics only)
docs/       datasets.md (sources + licenses), judge rubric, model/dataset card drafts, licenses.md
tests/      unit tests with the model mocked
```

> Not affiliated with Lexsi Labs. Built as a reference/friction-discovery project for the
> AI Safety, Red Teaming and Alignment track.
