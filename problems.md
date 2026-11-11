# Problems log

The most important deliverable. Every install error, version conflict, unclear/missing doc,
silent failure, confusing API, or license surprise in the five Lexsi tools (CuratorKIT,
AlignTune, SafeTune, AuditKIT, CircuitKIT) and in Colab/HF gets an entry here:
**tool, what I tried, exact error, workaround, and what the docs should say.**

Tags: `install`, `version`, `docs`, `api`, `license`, `compute`, `safety`.

Status legend: 🔴 blocker · 🟠 friction · 🟡 minor · ⚪ anticipated (not yet hit).

---

### P-1 — No local GitHub auth to create the repo · `compute` · 🟠
- **Where:** local build machine (not a Lexsi tool).
- **Tried:** `gh repo create` / `git push` to a new private repo `setusher/Sentinel-lexsi`.
- **Found:** `gh` reports "not logged into any GitHub hosts"; no credential helper, no token
  env, no `~/.git-credentials`. The sibling `sentinel` repo had pushed before via a
  since-expired in-memory credential.
- **Workaround:** build and commit locally; set the `origin` remote; push after the user
  runs `gh auth login` (or creates the empty private repo). Does not block development.

### P-2 — Python floor conflict across the five tools · `install` · 🟠
- **Found (from each tool's `pyproject`/README):** SafeTune requires **Python ≥ 3.12**;
  CuratorKIT and AlignTune require ≥ 3.11; AuditKIT and CircuitKIT require ≥ 3.10.
- **Impact:** a single shared environment must be ≥ 3.12 to include SafeTune. Colab's default
  Python must be ≥ 3.12 or SafeTune won't install.
- **Workaround:** one notebook per stage, each with its own install; the shared `common/`
  package targets 3.11. **To verify on Colab** (what Python Colab ships right now).
- **Docs should say:** state the Python floor prominently; SafeTune's 3.12 requirement is a
  real barrier on older Colab runtimes.

### P-3 — Mutually incompatible `transformers` / `torch` pins · `version` · 🔴 (design-forcing)
- **Found:** AuditKIT `[transformers]` extra pins `transformers>=5.15,<5.22`; CircuitKIT pins
  `transformer-lens==3.8.0` with `transformers>=5.15,<6`; AlignTune vendors
  `transformers==5.14.1` and `trl==1.7.1`; CuratorKIT `[trl]` extra wants `transformers>=5.15,<6`.
  These ranges cannot all be satisfied in one environment.
- **Impact:** the tools cannot share a single venv/notebook.
- **Workaround:** **one install per notebook/stage**; the shared harness avoids the heavy
  stack by using AuditKIT **core** (zero-deps) with a plain `list[str] -> list[str]` model
  callable, so scoring runs next to whichever tool a stage installs. Colab ships torch
  pre-installed — do **not** reinstall torch (reinstalling risks CUDA/arch mismatch).
- **Docs should say:** publish a compatibility matrix; warn that the kits are not co-installable.

### P-4 — Four of five tools are LSAL (noncommercial) · `license` · 🟠
- **Found:** CuratorKIT = LSAL v1.1; AuditKIT, SafeTune, CircuitKIT = LSAL v1.2 — all
  source-available, **free only for research/teaching**; organizational/commercial use needs
  written permission (LSAL §1A). AlignTune core = MIT (its optional `[curation]` extra pulls
  CuratorKIT = LSAL; `[unsloth]` backend pulls AGPL-3.0 components).
- **Impact:** matters for any hackathon submission or org use; recorded in `docs/licenses.md`.

### P-5 — AuditKIT README inconsistencies · `docs` · 🟡
- **Found:** README says version 1.1.2 while `pyproject` says 1.1.7; the top-level README lists
  an "over-refusal" red-team probe while `src/auditkit/redteam/README.md` lists a `refusal`
  probe (contradiction); no `ASR`/CI definition, no best-of-N, no jailbreak-template source,
  and almost no function signatures are given.
- **Impact:** ASR-with-CI, best-of-N, and JailbreakHub templates appear to be **user-supplied**;
  the honest plan is to port those from Sentinel and use AuditKIT for the runner + comparison.
  **To verify** against the installed package via `inspect.signature`.

### P-6 — SafeTune `evaluate()` needs a gated 7B judge on a 16 GB T4 · `compute` · 🟠
- **Found:** `safetune.evaluate.evaluate(...)` needs a GPU and a judge model; the default judge
  `allenai/wildguard` is a **gated ~14.5 GB** model — tight/gated on a free T4.
- **Planned workaround:** use the ported deterministic refusal judge for the comparable
  cross-model number; treat SafeTune's judge-based score as a separate, non-comparable metric.
  **To verify** on Colab.

### P-7 — CircuitKIT: Qwen2.5 not validated on real weights; no refusal API · `api`/`compute` · 🟠
- **Found:** CircuitKIT claims Qwen-family "production support" but lists only Cohere/SmolLM3 as
  "validated on real weights"; it exposes no refusal-specific function (refusal appears only in
  example notebooks); it pins `transformer-lens==3.8.0` on a heavy stack and says "import
  circuitkit before transformer_lens".
- **Impact:** stage 05 is the riskiest. Per spec rule 5, if it can't run on a T4 / doesn't
  support Qwen2.5, it is **stubbed, marked incomplete, and logged** — not faked.

### P-8 — CuratorKIT generation needs a served LLM; 0.5B may fail the JSON judge · `api` · ⚪
- **Found:** generation routes through **LiteLLM** to an OpenAI-compatible endpoint
  (vLLM / `transformers serve` / Ollama / OpenAI); the grounding/reward gates use an LLM judge
  that returns JSON, with `judge_on_error="reject"` by default.
- **Risk:** a 0.5B generator/judge may emit invalid JSON often and reject nearly all rows.
- **Planned:** serve the local Qwen as an OpenAI-compatible endpoint in Colab (no paid API);
  smoke ~10 docs first; fall back to the 1.5B model for generation/judging if rejection is high.

### P-9 — SafeTune `RefusalDirectionTrainer` has no audit badge · `docs` · 🟡
- **Found:** `docs/reference/feature-map.md` lists `extract_refusal_direction` +
  `RefusalDirectionModel` + orthogonalize/restore as **Faithful**, but there is **no row for
  `RefusalDirectionTrainer`** (the class the runner example uses), so its audit status is
  unstated. `apply_resta` (the Recover method `ReStaTrainer` wraps) **is** Faithful.
- **Plan:** for the Steer path use the Faithful `extract_refusal_direction` API (as in
  `examples/quickstart/quickstart.py`), not the unbadged trainer; for Recover use `apply_resta`.
  Only describe Faithful methods as the paper's method.

---

## Anticipated (not yet hit)

- Colab preinstalled `torch`/`transformers` versions may conflict with a tool's pins even with
  per-notebook installs (`compute`/`version`).
- Private-repo clone in the Colab setup cell needs a GitHub token from Colab Secrets; the token
  must never appear in cell output (`safety`).
- Legal safety-benchmark slice filtered to legal-adjacent categories may be small (< 100); will
  report the real `n` and not pad (`safety`/measurement).
