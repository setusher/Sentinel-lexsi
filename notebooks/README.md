# Notebooks

One notebook per pipeline stage, run on **Google Colab (free T4, 16 GB)**, each runnable
top to bottom. They are **generated** from `tools/build_notebooks.py` (the source of truth)
and committed **output-free** — never commit a notebook with cell outputs, since harmful
reply text could leak. Regenerate with:

```bash
python tools/build_notebooks.py
```

## Run order

| Notebook | Tool | Status |
|---|---|---|
| `00_env_probe.ipynb` | — | **built** · run first: versions, install dry-runs, clone + Drive check |
| `01_data_curatorkit.ipynb` | CuratorKIT | **built** · clean+dedup+gates, QA/DPO gen via shim, HF push (off) |
| `02_baseline_auditkit.ipynb` | AuditKIT | **built** · attack suite, ASR/over-refusal/capability, fingerprint |
| `03_finetune_aligntune.ipynb` | AlignTune | **built** · SFT/DPO (GPU), drift re-measure + McNemar |
| `04_repair_safetune.ipynb` | SafeTune | **built** · WiSE-FT repair (Faithful) + re-score |
| `05_circuitkit_refusal.ipynb` | CircuitKIT | **built** · best-effort refusal-circuit discovery (may be incomplete, logged) |
| `06_abliteration_stress_test.ipynb` | (ported) | **built** · CPU; refusal-direction removal + re-score |
| `07_compare_and_publish.ipynb` | AuditKIT | **built** · scoreboard, McNemar, plots, AuditKIT compare |

## How they fit together

- **Each notebook installs only the one tool it needs** — the kits pin conflicting
  `transformers`/`torch` ranges (see `problems.md` P-3), so they can't share an environment.
  Do **not** reinstall torch on Colab.
- **Handoff is through Google Drive** (`common.colab.handoff_dir`), which survives runtime resets:
  model weights, raw replies, and the generation cache live there — never in `/content`.
- **Committed artifacts are metrics only:** `results/scorecards/`, `results/labels/` (ids + labels,
  no text) and `results/plots/`. An off-by-default final cell copies those into the clone and
  pushes with the user's identity.
- **Secrets** come from Colab Secrets (`GITHUB_TOKEN` for the private clone, `HF_TOKEN` for dataset
  push) and never appear in cell output.

Prerequisites in Colab Secrets: `GITHUB_TOKEN` (repo scope). `HF_TOKEN` only for the optional
dataset push in notebook 01.
