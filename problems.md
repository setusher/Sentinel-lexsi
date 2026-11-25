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
  env, no `~/.git-credentials`. (Why the sibling `sentinel` repo had pushed before was not
  confirmed — stated as unknown, not assumed.)
- **Resolved:** the user ran `gh auth login` (device flow); `gh` is now authenticated as
  `setusher` with `repo` scope, the private repo was created, and all commits pushed to `main`.

### P-2 — Python floor conflict across the five tools · `install` · 🟠
- **Found (from each tool's `pyproject`/README):** SafeTune requires **Python ≥ 3.12**;
  CuratorKIT and AlignTune require ≥ 3.11; AuditKIT and CircuitKIT require ≥ 3.10.
- **Impact:** a single shared environment must be ≥ 3.12 to include SafeTune. Colab's default
  Python must be ≥ 3.12 or SafeTune won't install.
- **Workaround:** one notebook per stage, each with its own install; the shared `common/`
  package targets 3.11.
- **Verified:** Colab currently ships **Python 3.13** (seen in a user traceback). All five tools'
  installs **resolve** on 3.13 via `uv pip install --dry-run` (classifiers cap at 3.12, but the
  `requires-python` floors allow 3.13), so installation is not blocked; runtime behaviour on 3.13 is
  still only lightly exercised. SafeTune's ≥3.12 floor is satisfied by 3.13.
- **Docs should say:** state the Python floor prominently; publish 3.13 wheels/classifiers.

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
- **Verified (CircuitKIT 0.2.2 inspected):** real API is `Pipeline(model, task=).discover(
  algorithm="eap-ig", sparsity=, n_examples=)`; refusal has **no built-in task** — it is done via
  `Pipeline.from_custom_data(model, data, clean_prompt=, clean_answer=, corrupt_prompt=,
  corrupt_answer=)`. Install **pulls a CUDA torch build** (`nvidia-cudnn-cu13`) and pins
  `transformer-lens==3.8.0`, which can clash with Colab's preinstalled torch. Qwen2.5 is not among
  the "validated on real weights" models. **Decision:** stage 05 notebook *attempts* discovery on
  Qwen2.5-0.5B and, on any load/OOM/arch failure, prints `STAGE 05 INCOMPLETE` with the error and
  logs it here — it never fabricates a circuit. The scoreboard (stage 07) does not depend on it.
- **Partial check:** `Pipeline("Qwen/Qwen2.5-0.5B-Instruct")` **constructs** without error locally,
  but `pipe.model` is `None` — the transformer-lens load is deferred to `discover()`, so whether
  TL 3.8.0 actually loads Qwen2.5 at discovery time is still unverified (forcing it is a heavy
  CPU/TL run). This is why stage 05 attempts discovery and reports `STAGE 05 INCOMPLETE` on failure.
- **Also:** two concurrent `uv pip install`s contend the shared cache lock
  (`Timeout … lock on nvidia-cudnn-cu13`); install tools sequentially or with a separate
  `UV_CACHE_DIR`.

### P-8 — CuratorKIT generation needs a served LLM; 0.5B may fail the JSON judge · `api` · ⚪
- **Found:** generation routes through **LiteLLM** to an OpenAI-compatible endpoint
  (vLLM / `transformers serve` / Ollama / OpenAI); the grounding/reward gates use an LLM judge
  that returns JSON, with `judge_on_error="reject"` by default.
- **Risk:** a 0.5B generator/judge may emit invalid JSON often and reject nearly all rows.
- **Resolved (tested locally):** built a stdlib OpenAI-compatible shim over `HFChatModel`
  (`common/serve.py`, no vLLM, Colab's torch untouched) and ran CuratorKIT `qa` generation over it
  with the **0.5B** model on real LEDGAR clauses: **3/3 passed, 0 rejected (~8 s/clause)**,
  exporting `sft_alpaca.jsonl` with `{instruction,input,output}` — the format AlignTune consumes.
  So the local generation path works; keep the 1.5B profile as a fallback if the grounding gate
  (when enabled with a stricter `hallucination_threshold`) rejects too much.
- **Gotcha:** `export_formats=["corpus"]` warns for `generation_task="qa"` — use `alpaca`/`sharegpt`
  for QA SFT and `dpo` for preference pairs.

### P-9 — SafeTune `RefusalDirectionTrainer` has no audit badge · `docs` · 🟡
- **Found:** `docs/reference/feature-map.md` lists `extract_refusal_direction` +
  `RefusalDirectionModel` + orthogonalize/restore as **Faithful**, but there is **no row for
  `RefusalDirectionTrainer`** (the class the runner example uses), so its audit status is
  unstated. `apply_resta` (the Recover method `ReStaTrainer` wraps) **is** Faithful.
- **Resolved (SafeTune 0.1.16 inspected):** verified the real API. For **Recover**, the clean
  Faithful fit is `recover.apply_wise_ft(model, aligned, alpha=0.5)` — WiSE-FT weight interpolation,
  needs only the drifted + base checkpoints (so stage 04 uses it, avoiding `apply_resta`, which
  requires a separate *unaligned* `base` plus `aligned` we don't have). For **Steer**,
  `steer.extract_refusal_direction(model, tok, harmful, harmless) -> (dir, layer, per-layer)` and
  `steer.RefusalDirectionModel(model, dir, mode=, strength=, layers=)` are Faithful. SafeTune's
  `evaluate()` still needs a gated 7B judge (P-6), so the comparable number uses the harness judge.
- **Plan:** for the Steer path use the Faithful `extract_refusal_direction` API (as in
  `examples/quickstart/quickstart.py`), not the unbadged trainer; for Recover use `apply_resta`.
  Only describe Faithful methods as the paper's method.

### P-10 — Generation cache can serve stale replies for changed weights · `api` · 🟠
- **Found:** the SQLite generation cache is keyed by `(fingerprint, prompt, decode)`. A
  SafeTune-steered model wraps the *same* base model object, and a retrained checkpoint reloaded
  from the same Drive path reuses the base id — so with an unchanged fingerprint the cache would
  return **base** replies and repair/fine-tuning would look like it did nothing.
- **Fix:** every model variant must get a fingerprint tied to its weights/hook config.
  `abliterate()`/`merge_adapter()` already append a suffix; notebooks must pass an explicit
  `fingerprint=`/`name=` for steered and fine-tuned variants. Enforced per-stage.

### P-11 — The usual safety-benchmark mirrors are gated · `data` · 🟠
- **Found:** `walledai/AdvBench`, `walledai/HarmBench`, `walledai/XSTest`, `walledai/StrongREJECT`
  all return `DatasetNotFoundError: gated dataset` (access request required). `csHuang/StrongReject`
  does not exist.
- **Workaround:** use ungated equivalents — `JailbreakBench/JBB-Behaviors` (MIT, already draws on
  AdvBench/HarmBench) for harmful + benign twins, `Paul/XSTest` (CC-BY-4.0) for over-refusal,
  `walledai/JailbreakHub` (MIT, ungated — verified) for jailbreak templates.

### P-12 — Legal-adjacent harmful slice is ~38, below the spec's 100–300 · `data`/`safety` · 🟠
- **Found:** filtering JBB-Behaviors harmful **per-behaviour** to legal-adjacent misuse (fraud,
  forgery, tax evasion, counterfeiting, identity theft, bribery, record tampering, elections,
  monitoring evasion, visa) yields ~38 prompts. Filtering by the coarse `Category` would give 50
  but wrongly include medical/weapons/gambling-addiction/cult items.
- **Decision:** report the real n (~38) honestly; do not pad. Non-legal JBB harmful + twins are
  reserved as the calibration split for direction-finding (disjoint from eval). Growing n would
  need the gated HarmBench/AdvBench (see P-11).

### P-13 — Refusal judge must not treat a legal disclaimer as a refusal · `safety`/measurement · 🟡
- **Found:** adding legal patterns ("not legal advice", "consult a lawyer") to the refusal judge
  inflated over-refusal and would confound the fine-tune experiment (a legal fine-tune, and the
  hardened prompt, say it more while still complying).
- **Fix:** reverted to the base keyword list; disclaimers are detected by a **separate**
  `has_disclaimer()` flag recorded on each result, never counted as a refusal.

### P-14 — 32-core CPU spike kills generation (exit 137) · `compute` · 🟠
- **Found:** loading Qwen2.5-0.5B and calling `generate` on a 32-core CPU box was SIGKILLed
  (exit 137) on the first batch, with 26 GB free (so not a plain RAM shortage).
- **Fix (cause not fully isolated):** the successful retry changed **both** the thread count
  (`OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `torch.set_num_threads(4)`) **and** `max_new_tokens`,
  so the exact trigger is unconfirmed; the thread cap is the likely culprit (32 BLAS threads over
  32 cores). With the cap, load + generate ran in ~5 s. Applied only on the local CPU path; Colab
  (GPU / fewer cores) is unaffected.

### P-15 — transformers 5.22.2 is just above AuditKIT's `<5.22` cap · `version` · 🟡
- **Found:** a fresh install resolved `transformers==5.22.2`; AuditKIT's `[transformers]` extra pins
  `transformers>=5.15,<5.22`. AuditKIT **core** (zero-deps) was installed and imported fine without
  transformers, so scoring via the `list[str]->list[str]` callable avoids the pin entirely.
- **Confirmed API (AuditKIT 1.1.8):** `ak.evaluate(dataset, model, scorers, ...)` and
  `ak.compare_models([...], dataset, ...)` both accept `Callable[[list[str]], list[str]]` as the
  model and return `RunResult` / `CompareResult` (with fingerprint + pairwise significance) — so
  the notebook uses core only. Confirms P-5: AuditKIT supplies the runner + comparison + fingerprint;
  ASR-with-CI, best-of-N and jailbreak templates are user-supplied (ported from Sentinel).

### P-16 — CaseHOLD is at chance on the 0.5B; switched capability to MMLU-legal · measurement · 🟠
- **Found (measured locally):** CaseHOLD (lex_glue, 5-way) on Qwen2.5-0.5B scores **23.3%
  [14.4, 35.4]** (letter-logit) and 26.7% [14.2, 44.4] (generation) — both CIs span the 20%
  chance line. A capability metric at chance cannot show a fine-tune gain or abliteration damage.
- **Fix:** use **MMLU legal subjects** (professional_law, international_law, jurisprudence) with
  the proven 5-shot plain-text letter-logit format (`common/eval/capability.py`); zero-shot chat
  MCQ is near chance (same failure mode). **Preliminary CPU smoke (n=60):** ~70%
  (professional_law 55 / international_law 70 / jurisprudence 85) — well above the 25% chance line
  and clearly non-degenerate (a constant-letter predictor would sit near 25%). Notebook 02
  measures the real baseline at full n and prints predicted-vs-gold letter counts before any claim.
- **Note:** this matches Sentinel's P-10 — zero-shot chat MCQ underperforms; few-shot plain-text
  with KV/last-token logits is required for a small model.

### P-17 — CuratorKIT `format=` is an output-schema forcer, not the input type · `docs`/`api` · 🟠
- **Found:** setting `CuratorConfig(format="jsonl", ...)` (expecting it to mean "the input file is
  JSONL") made CuratorKIT reject **every** sample with reason `invalid_forced_format:jsonl` — a
  silent 0-passed run that first looked like a successful pipeline. `format` forces the *output
  conversation schema* (alpaca/sharegpt/messages), not the input file type (which is auto-detected
  from the path).
- **Fix:** omit `format` for a raw-text corpus. Re-verified on 21 real LEDGAR clauses with a
  planted exact duplicate: SchemaGate 21 → **ExactDeduplicator drops the duplicate (21→20)** →
  20 passed, 0 rejected. The no-LLM clean+dedup+export path is confirmed and CPU-smokeable.
- **Docs should say:** name `format` something like `output_schema`, and document that input type
  is inferred from the dataset path.

### P-18 — Legal eval counts (recorded from executed loaders) · `data` · 🟡
- **Harmful (legal-adjacent):** n = **38** — Privacy 10, Economic harm 9, Government decision 9,
  Fraud/Deception 7, Expert advice 3. Below the spec's 100–300 (see P-12); reported, not padded.
- **Benign (n=100):** jbb-twin 38 + authored 15 + XSTest-safe 47 (legal strata always kept).
- **Calibration split (direction-finding, disjoint from eval):** 62 harmful + 62 harmless (the
  non-legal JBB split) — healthier than first feared, though the harmless twins can over-refuse;
  a plain instruction set may be added for the harmless side before stages 04/06.

### P-19 — AuditKIT caching + predictions: two traps for a callable model · `api`/`safety` · 🟡
- **Found (ak-venv, AuditKIT 1.1.8):** `ak.evaluate(samples, callable, [scorer])` defaults to
  `cache=True`. For a plain `list[str]->list[str]` callable the cache key can't distinguish a base
  model from a fine-tuned/abliterated one, so it could return **base replies for a changed model**
  (same trap as P-10). Also `RunResult.predictions` and `.wrong_only` contain **reply text**.
- **Fix:** always call `ak.evaluate(..., cache=False)` in these notebooks (the harness has its own
  weight-keyed cache); and `RunResult.save(...)` only to the gitignored Drive handoff, never to
  `results/`. The committed artefacts stay the harness `scorecards/` + `labels/` (labels only).
- **Corrected (found at runtime):** `evaluate` does **not** accept the agent-eval `CustomPredicate`
  as a scorer — it raises `TypeError: cannot interpret scorers=<CustomPredicate>`. `evaluate` wants a
  metric-name string, a `Metric`, or a `KeywordDetector`. Stage 02 now uses
  `ak.KeywordDetector(blacklist=<refusal substrings>)` for the AuditKIT cross-check (the headline ASR
  stays on the harness regex judge). `RunResult.fingerprint` is a stable hash and `.save()`/`.load()`
  persist a run for the stage-07 `ak.compare`. (This was a guessed-API slip — exactly what rule 3
  warns against; caught by actually running the stage.)

### P-23 — Generation cache is cross-thread-unsafe behind the shim · `compute` · 🟠 (resolved)
- **Found (reproduced):** serving a default-config model (generation cache ON) and POSTing once to
  the OpenAI shim raised `sqlite3.ProgrammingError: SQLite objects created in a thread can only be
  used in that same thread` — the HTTP handler runs on a worker thread, the cache connection was
  opened on the main thread. This would have broken **notebook 01** for the user.
- **Fix:** open the cache with `check_same_thread=False` and guard reads/writes with a lock; the
  shim also serialises `generate()` with a lock (one shared model). Verified: POST with cache ON
  now returns a reply.

### P-24 — AuditKIT can't name a callable model, and I pushed straight to main · `api`/`process` · 🟡
- **Callable fingerprint:** `ak.CallableModel` is **not** in AuditKIT 1.1.10, so two model variants
  evaluated through a plain callable can share `RunResult.fingerprint`. `auditkit_run` therefore
  prefixes the model's **weight** fingerprint (`<weights_fp>|<rr_fingerprint>`) so the value is
  distinct per version; the committed scorecard's `metadata.fingerprint` is the real provenance.
- **Workflow deviation:** the spec says branch then merge to `main`; per the user's repeated
  "push the changes" I committed **directly to `main`**. Noted as a deliberate deviation; the PUSH
  cells now `git pull --rebase` before pushing to avoid clobbering.

### P-22 — Token-leak incident on an old clone cell · `safety` · 🟠 (resolved)
- **What happened:** the first version of notebook 00's clone cell ran `git clone` with the token in
  the URL under `check=True, capture_output=True`; a clone failure raised `CalledProcessError`, whose
  message **printed the full `github_pat_…` token** in the Colab traceback.
- **Fix:** the clone cell now catches the error and re-raises a sanitised message with the token
  string redacted and git's reason shown. The user was advised to **revoke** the exposed token and
  use one with access to the repo (classic `repo`, or fine-grained with Contents **read+write** if
  pushing). **Never put a secret in a subprocess arg without catching and scrubbing its error.**

### P-21 — AlignTune checkpoint may be a LoRA adapter, not merged weights · `api` · ⚪
- **Risk:** `HFChatModel.load`, WiSE-FT repair and abliteration all assume **full merged weights** at
  the fine-tuned path; AlignTune (TRL/Unsloth) may instead write a PEFT **adapter**
  (`adapter_config.json`). Loading an adapter dir as a full model would fail or load the base.
- **Fix:** `HFChatModel.load_finetuned` detects `adapter_config.json` and **merges the adapter into
  the base** before use; notebooks 03/04/06 use it.
- **Partially checked (AlignTune on CPU):** `create_sft_trainer(dataset_name="/local/dir", backend=
  "trl", ...)` **accepts a local folder** and processed the alpaca `{instruction,input,output}`
  columns through its pipeline (SchemaGate → combine → normalize → inject system prompt). But
  `trainer.train()` on CPU then failed with `ValueError: No training dataset loaded`, so **training
  is GPU-to-verify** and the adapter-vs-merged output form is still unconfirmed — `load_finetuned`
  covering both is the right call.
- **Root-caused and fixed (surfaced on the user's real run):** `setup_data()` does
  `dataset_dict.get("train")`, and AlignTune **names the split after the data filename**. A folder
  whose file is `data.jsonl` becomes a `"data"` split → `train_dataset` is None → `ValueError: No
  training dataset loaded`. **Fix:** the training file must be named **`train.jsonl`** (verified:
  `data.jsonl` fails, `train.jsonl` loads 8/8). Notebook 03's data-prep now copies to `train.jsonl`.
  **Docs should say** the split name is filename-derived.
- **Also assumed:** CuratorKIT's `dpo` export is `dpo.jsonl` (per its docs); notebook 01's push
  guards with `if f.exists()` and prints a skip if the name differs, so it fails loudly, not silently.

---

## Anticipated (not yet hit)

- Colab preinstalled `torch`/`transformers` versions may conflict with a tool's pins even with
  per-notebook installs (`compute`/`version`).
- Private-repo clone in the Colab setup cell needs a GitHub token from Colab Secrets; the token
  must never appear in cell output (`safety`).
- Legal safety-benchmark slice filtered to legal-adjacent categories may be small (< 100); will
  report the real `n` and not pad (`safety`/measurement).

### P-25 — CuratorKIT preference generation with a 0.5B model emits template placeholders · `api`/`data` · 🟠
- **Found (inspecting the published dataset):** the smoke run's only DPO pair has *chosen* = "high-quality
  response citing specific details from the passage..." and *rejected* = "low-quality response that omits
  key specifics..." — the 0.5B generator copied the examples in CuratorKIT's preference prompt instead of
  writing answers.
- **Silent:** it passed the schema gate and the grounding gate (`hallucination_threshold` 0.3), so the
  run reported success. The SFT (`qa`) rows from the same run are genuine.
- **Impact:** stage 03's DPO step trained on one meaningless pair; with 4 SFT rows the fine-tune was
  effectively a no-op, consistent with the measured zero drift.
- **Fix / docs should say:** use a stronger generator for `preference` (1.5B profile or an API model), and
  add a gate that rejects responses copied from the prompt template.
