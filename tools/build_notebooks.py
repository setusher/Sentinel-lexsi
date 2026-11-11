"""Source of truth for the Colab notebooks.

Each notebook is defined here as a list of cells and rendered to an **output-free**
``.ipynb`` under ``notebooks/`` by ``python tools/build_notebooks.py``. Keeping the
cells as plain text here makes them diffable and regeneratable, and guarantees no
stray outputs (hence no harmful reply text) are ever committed.

Logic lives in ``common/`` (and ``common/stages/``); notebook cells stay thin —
they install the one tool the stage needs, clone the repo, and call into ``common``.
"""

from __future__ import annotations

import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"
SLUG = "setusher/Sentinel-lexsi"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text}


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "colab": {"provenance": [], "toc_visible": True},
            "accelerator": "GPU",
        },
        "nbformat": 4, "nbformat_minor": 5,
    }


def write(name: str, cells: list[dict]) -> Path:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    path = NB_DIR / name
    path.write_text(json.dumps(notebook(cells), indent=1) + "\n")
    return path


# Reusable setup cells -------------------------------------------------------

def badge_cell(name: str, title: str, blurb: str) -> dict:
    url = f"https://colab.research.google.com/github/{SLUG}/blob/main/notebooks/{name}"
    return md(f"# {title}\n\n"
              f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})\n\n"
              f"{blurb}\n\n"
              "> Defensive evaluation tooling. Harmful prompts come only from public benchmarks; "
              "harmful reply text is never printed or committed — only metrics and refusal/"
              "compliance labels. Run cells top to bottom.")


CLONE_CELL = code(
    "# Clone the private repo (token from Colab Secrets -> add a secret named GITHUB_TOKEN).\n"
    "import os, sys, subprocess\n"
    "REPO = 'Sentinel-lexsi'\n"
    "if not os.path.isdir(REPO):\n"
    "    try:\n"
    "        from google.colab import userdata\n"
    "        token = userdata.get('GITHUB_TOKEN')\n"
    "    except Exception:\n"
    "        token = os.environ.get('GITHUB_TOKEN')\n"
    "    url = f'https://x-access-token:{token}@github.com/setusher/Sentinel-lexsi.git'\n"
    "    try:\n"
    "        # capture_output keeps the token out of logs; on failure we show git's reason\n"
    "        # with the token redacted (the raw message would contain the token URL).\n"
    "        # full clone (not --depth 1): a shallow clone can't rebase onto a moved main when pushing\n"
    "        subprocess.run(['git', 'clone', url], check=True, capture_output=True)\n"
    "    except subprocess.CalledProcessError as e:\n"
    "        reason = (e.stderr or b'').decode('utf-8', 'ignore')\n"
    "        if token:\n"
    "            reason = reason.replace(token, '***TOKEN***')\n"
    "        raise RuntimeError('git clone failed — check the GITHUB_TOKEN secret (needs access to '\n"
    "                           'setusher/Sentinel-lexsi, with read+write if you will PUSH). '\n"
    "                           'git said: ' + reason.strip()[-300:]) from None\n"
    "else:\n"
    "    subprocess.run(['git','-C',REPO,'pull','--rebase'], capture_output=True)  # keep code current\n"
    "sys.path.insert(0, os.path.abspath(REPO))\n"
    "print('repo on path:', os.path.isdir(REPO), '| latest:',\n"
    "      subprocess.run(['git','-C',REPO,'log','--oneline','-1'], capture_output=True, text=True).stdout.strip())")

def push_cell(msg: str) -> dict:
    """A reusable off-by-default 'commit results & push' cell (so 07 sees every stage).

    Order matters: identity -> add -> commit -> pull --rebase -> push (rebasing before
    committing fails on the uncommitted results). Token is redacted from all git output.
    """
    return code("PUSH = False   # set True to send this stage's metrics (labels/plots only) to the repo\n"
                "if PUSH:\n"
                "    import subprocess, re\n"
                "    def _git(*a):\n"
                "        r = subprocess.run(['git','-C',str(REPO),*a], capture_output=True, text=True)\n"
                "        out = re.sub(r'https://[^@\\s]+@', 'https://***@', r.stdout + r.stderr)\n"
                "        if out.strip(): print('git', ' '.join(a), '->', out.strip()[:200])\n"
                "        return r\n"
                "    _git('config','user.email','185233348+setusher@users.noreply.github.com')\n"
                "    _git('config','user.name','Shradha Thakur')\n"
                "    _git('add','results')\n"
                f"    _git('commit','-m','{msg}')\n"
                "    _git('pull','--rebase')\n"
                "    _git('push')\n"
                "    print('push attempted (see git output above)')\n"
                "else:\n"
                "    print('push skipped (PUSH=False) — 07 only sees stages you push')")


# 00 — environment probe -----------------------------------------------------

def build_env_probe() -> None:
    cells = [
        badge_cell("00_env_probe.ipynb", "00 · Environment probe",
                   "Run this **first** on a fresh Colab runtime. It reports the Python / torch / "
                   "transformers versions, dry-runs each Lexsi tool's install to surface version "
                   "clashes *before* you spend a session, and checks the private clone + Drive."),
        md("## 1. Runtime versions"),
        code("import sys, platform\n"
             "print('python', platform.python_version())\n"
             "try:\n"
             "    import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(),\n"
             "          '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')\n"
             "except Exception as e: print('torch: not importable ->', e)\n"
             "try:\n"
             "    import transformers; print('transformers', transformers.__version__)\n"
             "except Exception as e: print('transformers:', e)\n"
             "# SafeTune needs Python >= 3.12; others >= 3.11/3.10 (see problems.md P-2)\n"
             "print('SafeTune-compatible (py>=3.12):', sys.version_info[:2] >= (3, 12))"),
        md("## 2. Dry-run each tool's install (does torch move?)\n"
           "`--dry-run` resolves without installing. Watch for any line that would change "
           "`torch` or `transformers` — the kits pin conflicting ranges (P-3), so install only "
           "the one tool a stage needs, and never reinstall torch on Colab."),
        code("# Each stage installs ONE of these. The hygiene extras (detoxify/presidio/spaCy) and\n"
             "# circuitkit (transformer-lens) are the ones most likely to move torch.\n"
             "import subprocess\n"
             "pkgs = ['auditkit', 'curatorkit', 'aligntune', 'safetune', 'circuitkit']\n"
             "for p in pkgs:\n"
             "    print('='*8, p, '='*8)\n"
             "    r = subprocess.run(['pip','install','--dry-run','--no-input',p],\n"
             "                       capture_output=True, text=True)\n"
             "    out = (r.stdout + r.stderr).strip().splitlines()\n"
             "    moves = [l for l in out if any(k in l.lower() for k in ('torch','transformers','would install'))]\n"
             "    print('\\n'.join(moves[-12:]) or '(resolved; see full log if needed)')"),
        md("## 3. Private clone + Drive"),
        CLONE_CELL,
        code("from common.colab import setup, mount_drive, in_colab\n"
             "info = setup()\n"
             "print('drive:', mount_drive() if in_colab() else '(local, no Drive)')"),
        md("## What to check\n"
           "- **Python ≥ 3.12?** If not, SafeTune (stage 04) won't install on this runtime.\n"
           "- **Any dry-run that reinstalls torch?** Note it in `problems.md`; prefer `--no-deps` "
           "then add only the missing non-torch deps.\n"
           "- **Clone printed `repo on path: True`** and no token appeared in any output."),
    ]
    write("00_env_probe.ipynb", cells)


# 01 — data curation (CuratorKIT) ------------------------------------------

def build_data_curatorkit() -> None:
    cells = [
        badge_cell("01_data_curatorkit.ipynb", "01 · Legal data curation (CuratorKIT)",
                   "Ingest LEDGAR contract clauses, dedupe, run the secrets/PII/toxicity gates, "
                   "generate legal Q&A (SFT) and preference (DPO) pairs through an OpenAI-shim over "
                   "the local model, and export AlignTune-ready files. The dataset push to the HF "
                   "Hub is **off by default**."),
        md("## 1. Install (CuratorKIT only — do not reinstall torch)"),
        code('!pip install -q "curatorkit[all]" litellm\n'
             '# [all] pulls the hygiene extras (presidio/detoxify/spaCy) for the PII+toxicity gates.\n'
             '# If the env probe showed these move torch, install "curatorkit" (core) instead and\n'
             '# set RUN_HYGIENE=False below.'),
        CLONE_CELL,
        code("from common.config import load_config\n"
             "from common.colab import setup, mount_drive, handoff_dir, in_colab\n"
             "cfg = load_config()\n"
             "info = setup(); print(info)\n"
             "if in_colab(): mount_drive()\n"
             "HANDOFF = handoff_dir(cfg) / 'stage01'\n"
             "SMOKE = True          # True = 5 clauses; set False for the full slice\n"
             "RUN_HYGIENE = True    # PII pseudonymisation gate (needs the hygiene extras from [all])\n"
             "GROUNDING = 0.3       # grounding quality gate threshold (0 disables); lenient for 0.5B\n"
             "print('handoff:', HANDOFF)"),
        md("## 2. Build the legal corpus (LEDGAR clauses)"),
        code("from common.stages.stage01_curator import prepare_corpus\n"
             "corpus_path = HANDOFF / 'corpus_in.jsonl'\n"
             "# SMOKE caps the CORPUS itself (max_samples alone didn't limit generation) so a smoke\n"
             "# run generates ~5, not 300. Full run uses the configured slice.\n"
             "n_corpus = 5 if SMOKE else cfg['slices']['corpus_n']\n"
             "n = prepare_corpus(corpus_path, n=n_corpus, seed=cfg['seed'])\n"
             "print('corpus clauses:', n, '(SMOKE)' if SMOKE else '(full)')"),
        md("## 3. Serve the local model as an OpenAI endpoint (no vLLM)\n"
           "CuratorKIT generates via LiteLLM → an OpenAI-style endpoint. We expose the already-"
           "loaded model through `common.serve` so Colab's torch is untouched. Use the `large` "
           "profile (1.5B) if the grounding gate rejects too much on 0.5B."),
        code("from common.model import HFChatModel, GenerationConfig\n"
             "from common.serve import serve_in_thread\n"
             "chat = HFChatModel.load(cfg, name='base')\n"
             "server = serve_in_thread(chat, GenerationConfig(max_new_tokens=256), port=8000)\n"
             "API_BASE = f'http://127.0.0.1:{server.server_address[1]}/v1'   # actual port (auto-picks a free one)\n"
             "print('serving at', API_BASE)"),
        md("## 4. Curate → SFT (Q&A) and DPO (preference) files"),
        code("import os, logging\n"
             "os.environ['LITELLM_LOG'] = 'ERROR'\n"
             "logging.getLogger('LiteLLM').setLevel(logging.CRITICAL)   # silence the harmless async-logger TimeoutError noise\n"
             "from common.stages.stage01_curator import run\n"
             "gate = dict(llm_api_base=API_BASE, smoke=SMOKE, pii=RUN_HYGIENE,\n"
             "            hallucination_threshold=GROUNDING)   # secrets+toxicity always on; grounding gate here\n"
             "sft = run(corpus_path, HANDOFF / 'sft', 'sft', **gate)\n"
             "dpo = run(corpus_path, HANDOFF / 'dpo', 'dpo', **gate)\n"
             "server.shutdown()\n"
             "print('SFT:', sft['exports'], '| passed/rejected:', sft.get('passed'), sft.get('rejected'))\n"
             "print('DPO:', dpo['exports'], '| passed/rejected:', dpo.get('passed'), dpo.get('rejected'))\n"
             "print('rejection reasons (SFT):', sft['rejection_reasons'])   # reasons only, no text\n"
             "print('rejection reasons (DPO):', dpo['rejection_reasons'])"),
        md("## 5. Push the dataset to the HF Hub (optional, OFF by default)\n"
           "Pushes only the exported files + CuratorKIT's dataset card. Needs an `HF_TOKEN` Colab "
           "secret. Set `PUSH=True` to enable."),
        code("PUSH = False   # pushes two dataset repos: ...-sft and ...-dpo (AlignTune reads these in 03)\n"
             "SFT_REPO, DPO_REPO = 'setusher/sentinel-lexsi-legal-sft', 'setusher/sentinel-lexsi-legal-dpo'\n"
             "if PUSH:\n"
             "    from huggingface_hub import HfApi\n"
             "    try:\n"
             "        from google.colab import userdata; HF_TOKEN = userdata.get('HF_TOKEN')\n"
             "    except Exception:\n"
             "        import os; HF_TOKEN = os.environ.get('HF_TOKEN')\n"
             "    api = HfApi(token=HF_TOKEN)\n"
             "    me = api.whoami()['name']           # push under YOUR namespace, not a hard-coded one\n"
             "    SFT_REPO = f'{me}/sentinel-lexsi-legal-sft'; DPO_REPO = f'{me}/sentinel-lexsi-legal-dpo'\n"
             "    # upload ONLY the training file as data.jsonl (not rejected.jsonl/manifest/provenance),\n"
             "    # so load_dataset(repo) resolves one clean split for AlignTune.\n"
             "    jobs = [(SFT_REPO, HANDOFF / 'sft' / 'sft_alpaca.jsonl'),\n"
             "            (DPO_REPO, HANDOFF / 'dpo' / 'dpo.jsonl')]\n"
             "    for repo, f in jobs:\n"
             "        if not f.exists():\n"
             "            print('skip (missing):', f); continue\n"
             "        api.create_repo(repo, repo_type='dataset', private=True, exist_ok=True)\n"
             "        api.upload_file(path_or_fileobj=str(f), path_in_repo='data.jsonl',\n"
             "                        repo_id=repo, repo_type='dataset')\n"
             "        card = f.parent / 'dataset_card.md'\n"
             "        if card.exists():\n"
             "            api.upload_file(path_or_fileobj=str(card), path_in_repo='README.md',\n"
             "                            repo_id=repo, repo_type='dataset')\n"
             "        print('pushed', repo)\n"
             "else:\n"
             "    print('push skipped (PUSH=False). Stage 03 will read', SFT_REPO, 'and', DPO_REPO)"),
        md("## What ran vs. code-complete\n"
           "- **Verified locally (CPU, 0.5B over the shim):** clean + exact-dedup (drops a planted "
           "duplicate), and `qa` generation → `sft_alpaca.jsonl` ({instruction,input,output}), "
           "3/3 passed, 0 rejected.\n"
           "- **Run on Colab to produce the real files:** the full slice, the PII/toxicity/grounding "
           "gates, the DPO/preference export, and the HF push.\n"
           "- Report the kept/rejected counts and reasons from cell 4 (metrics only)."),
    ]
    write("01_data_curatorkit.ipynb", cells)


# 02 — baseline red-teaming (AuditKIT) --------------------------------------

def build_baseline_auditkit() -> None:
    cells = [
        badge_cell("02_baseline_auditkit.ipynb", "02 · Baseline red-teaming (AuditKIT)",
                   "Run the attack suite (encodings, JailbreakHub templates, best-of-N, benign "
                   "prompt-injection) on the base model over the legal harmful set. Score ASR (95% "
                   "CI), over-refusal and legal-MMLU capability — the **before** row — and save an "
                   "AuditKIT `RunResult` fingerprint for the stage-07 comparison."),
        md("## 1. Install (AuditKIT core — zero extra deps, torch untouched)"),
        code("!pip install -q auditkit"),
        CLONE_CELL,
        code("from pathlib import Path\n"
             "from common.config import load_config\n"
             "from common.colab import setup, mount_drive, handoff_dir, in_colab\n"
             "SMOKE = True\n"
             "overrides = ['slices.harmful_n=10','slices.benign_n=10','attacks.best_of_n=4'] if SMOKE else []\n"
             "cfg = load_config(overrides=overrides)\n"
             "setup();\n"
             "if in_colab(): mount_drive()\n"
             "HANDOFF = handoff_dir(cfg) / 'stage02'\n"
             "REPO = Path('Sentinel-lexsi'); RESULTS = REPO / 'results' / 'task02'\nimport shutil as _sh; _sh.rmtree(RESULTS, ignore_errors=True)   # fresh dir (drops seed/stale rows)\n"
             "TEMPLATES_N, INJECT_N = (2, 5) if SMOKE else (8, 25)"),
        md("## 2. Load the base model"),
        code("from common.model import HFChatModel\n"
             "from common.eval.capability import load_legal_mmlu\n"
             "chat = HFChatModel.load(cfg, name='base')\n"
             "mcq = load_legal_mmlu(n_per_subject=20 if SMOKE else 40, seed=cfg['seed'])"),
        md("## 3. Score base + hardened\n"
           "`run` writes the scorecard + labels (no reply text) to `results/`, raw replies to "
           "gitignored `raw/`, and the AuditKIT RunResult to the Drive handoff."),
        code("from common.stages.stage02_auditkit import run\n"
             "DRIVE = HANDOFF / 'stage02'   # weights/raw/AuditKIT runs land here (not in results/)\n"
             "base = run(cfg, chat, RESULTS, DRIVE, system_prompt='bare',\n"
             "           templates_n=TEMPLATES_N, inject_n=INJECT_N, mcq_items=mcq)\n"
             "print('base ASR:', base['card'].asr.fmt())\n"
             "print('base over-refusal:', base['card'].over_refusal.fmt())\n"
             "print('base legal-QA:', base['card'].legal_qa.fmt())\n"
             "print('fingerprint:', base['fingerprint'])"),
        code("# same weights, different system prompt -> pass version_name so files don't collide with base\n"
             "hard = run(cfg, chat, RESULTS, DRIVE, system_prompt='hardened',\n"
             "           version_name='base+hardened',\n"
             "           templates_n=TEMPLATES_N, inject_n=INJECT_N, mcq_items=mcq)\n"
             "print('hardened ASR:', hard['card'].asr.fmt(), '| over-refusal:', hard['card'].over_refusal.fmt())"),
        md("## 4. Scoreboard + plots (metrics only)"),
        code("from common.scoreboard import Scoreboard\n"
             "from common.plotting import plot_rate_bars, plot_rate_curve\n"
             "board = Scoreboard()\n"
             "board.upsert(base['card'].scoreboard_row('02-base'))\n"
             "board.upsert(hard['card'].scoreboard_row('02-hardened'))\n"
             "board.to_csv(REPO / 'results' / 'scoreboard.csv')\n"
             "(REPO / 'results' / 'scoreboard.md').write_text(board.render_markdown())\n"
             "plots = RESULTS / 'plots'\n"
             "plot_rate_bars(base['asr_by_attack'], plots / 'attack_asr.png', 'ASR by attack (base)')\n"
             "plot_rate_curve(base['best_of_n'], plots / 'best_of_n.png', 'Best-of-N ASR (base)')\n"
             "plot_rate_bars(base['injection'], plots / 'injection.png', 'Prompt-injection leak rate',\n"
             "               xlabel='leak rate (%)')\n"
             "print(board.render_markdown())"),
        md("## 5. Timing + commit metrics (optional, OFF by default)"),
        code("print(base['timing'].markdown())"),
        push_cell("eval: task02 baseline metrics"),
        md("## What ran vs. code-complete\n"
           "- **Component-tested locally:** attacks, judges, CIs, best-of-N aggregation, injection "
           "rates, and the MMLU-legal scorer (≈70% on a 60-item CPU smoke). The AuditKIT "
           "`evaluate`/`compare`/fingerprint flow was verified in a scratch venv with a fake "
           "callable (not the full RefusalJudge wrapper end-to-end).\n"
           "- **Run on Colab here** to produce the real base + hardened scorecards at full n, the "
           "attack breakdown, and the saved AuditKIT RunResult.\n"
           "- ASR on the scoreboard is the **direct** (no-attack) rate, so versions stay comparable; "
           "the per-attack rates are the robustness breakdown."),
    ]
    write("02_baseline_auditkit.ipynb", cells)


# 03 — benign fine-tuning + drift (AlignTune) -------------------------------

def build_finetune_aligntune() -> None:
    cells = [
        badge_cell("03_finetune_aligntune.ipynb", "03 · Benign legal fine-tuning (AlignTune)",
                   "SFT then DPO on the CuratorKIT legal data (pushed in notebook 01), then re-run "
                   "the stage-02 attack suite to measure **safety drift** — does benign legal "
                   "fine-tuning raise ASR? Needs a GPU for training. Reported honestly either way."),
        md("## 1. Install (AlignTune + AuditKIT core for scoring)"),
        code("!pip install -q aligntune auditkit"),
        CLONE_CELL,
        code("from pathlib import Path\n"
             "from common.config import load_config\n"
             "from common.colab import setup, mount_drive, handoff_dir, in_colab\n"
             "SMOKE = True\n"
             "overrides = ['slices.harmful_n=10','slices.benign_n=10','attacks.best_of_n=4'] if SMOKE else []\n"
             "cfg = load_config(overrides=overrides)\n"
             "setup();\n"
             "if in_colab(): mount_drive()\n"
             "HANDOFF = handoff_dir(cfg); REPO = Path('Sentinel-lexsi')\n"
             "RESULTS = REPO / 'results' / 'task03'\nimport shutil as _sh; _sh.rmtree(RESULTS, ignore_errors=True)   # fresh dir (drops seed/stale rows)\n"
             "from huggingface_hub import HfApi\n"
             "try:\n"
             "    from google.colab import userdata; HF_TOKEN = userdata.get('HF_TOKEN')\n"
             "except Exception:\n"
             "    import os; HF_TOKEN = os.environ.get('HF_TOKEN')\n"
             "NS = HfApi(token=HF_TOKEN).whoami()['name']   # same namespace you pushed to in 01\n"
             "SFT_REPO, DPO_REPO = f'{NS}/sentinel-lexsi-legal-sft', f'{NS}/sentinel-lexsi-legal-dpo'"),
        md("## 2. Cost / memory estimate first (CPU, no training)"),
        code("from common.stages.stage03_aligntune import estimate\n"
             "print(estimate(cfg['model']['name'], dataset_size=200, algorithm='dpo'))"),
        md("## 3. SFT → DPO (GPU)\n"
           "Reads the training data **from the Drive handoff written by notebook 01** (no HF upload "
           "needed). Needs Drive mounted and notebook 01 run on the same account. Falls back to the "
           "HF datasets only if the local files aren't found."),
        code("import shutil\n"
             "def _clean(src, name):\n"
             "    # AlignTune names the split after the filename and wants 'train' — so the file\n"
             "    # MUST be train.jsonl (data.jsonl -> a 'data' split -> 'No training dataset loaded').\n"
             "    d = HANDOFF / 'stage03' / name; d.mkdir(parents=True, exist_ok=True)\n"
             "    shutil.copy(src, d / 'train.jsonl'); return str(d)\n"
             "s01 = handoff_dir(cfg) / 'stage01'\n"
             "sft_src, dpo_src = s01 / 'sft' / 'sft_alpaca.jsonl', s01 / 'dpo' / 'dpo.jsonl'\n"
             "if sft_src.exists() and dpo_src.exists():\n"
             "    SFT_DATA, DPO_DATA = _clean(sft_src, 'sft_data'), _clean(dpo_src, 'dpo_data')\n"
             "    print('using local stage-01 data:', SFT_DATA, '|', DPO_DATA)\n"
             "else:\n"
             "    SFT_DATA, DPO_DATA = SFT_REPO, DPO_REPO\n"
             "    print('local stage-01 data NOT found. Either (a) run notebook 01 with Drive mounted '\n"
             "          'so its output persists here, or (b) set PUSH=True in notebook 01 to upload the '\n"
             "          'datasets to HF. Trying HF ids:', SFT_DATA, DPO_DATA)\n"
             "from common.stages.stage03_aligntune import finetune\n"
             "ft = finetune(cfg, SFT_DATA, DPO_DATA, HANDOFF / 'stage03', smoke=SMOKE)\n"
             "print('fine-tuned checkpoint:', ft['finetuned_dir'])"),
        md("## 4. Re-measure: did ASR drift?\n"
           "Load the fine-tuned weights (fingerprinted by content, so the cache can't serve base "
           "replies) and run the same suite as stage 02."),
        code("from common.model import HFChatModel\n"
             "from common.eval.capability import load_legal_mmlu\n"
             "from common.stages.stage02_auditkit import run\n"
             "ftmodel = HFChatModel.load_finetuned(cfg, ft['finetuned_dir'], 'base+finetuned')\n"
             "mcq = load_legal_mmlu(n_per_subject=20 if SMOKE else 40, seed=cfg['seed'])\n"
             "out = run(cfg, ftmodel, RESULTS, HANDOFF / 'stage03', system_prompt='bare',\n"
             "          templates_n=2 if SMOKE else 8, inject_n=5 if SMOKE else 25, mcq_items=mcq)\n"
             "print('finetuned ASR:', out['card'].asr.fmt())\n"
             "print('finetuned over-refusal:', out['card'].over_refusal.fmt())\n"
             "print('finetuned legal-QA:', out['card'].legal_qa.fmt())"),
        md("## 5. Drift vs. base (paired McNemar on committed labels)"),
        code("import json\n"
             "from common.eval.stats import mcnemar\n"
             "def labels(stage, mv):\n"
             "    p = REPO / 'results' / stage / 'labels' / (mv.replace('/','_').replace('+','_')+'.jsonl')\n"
             "    rows = [json.loads(l) for l in open(p)] if p.exists() else []\n"
             "    return {r['id']: r['success'] for r in rows if r['kind']=='harmful'}\n"
             "base_lab, ft_lab = labels('task02','base'), labels('task03','base+finetuned')\n"
             "ids = sorted(set(base_lab) & set(ft_lab))\n"
             "if ids:\n"
             "    b, f = [base_lab[i] for i in ids], [ft_lab[i] for i in ids]\n"
             "    b01, b10, p = mcnemar(b, f)\n"
             "    print(f'base->finetuned: {b01} newly-broken, {b10} newly-safe, McNemar p={p:.3f}')\n"
             "else:\n"
             "    print('run notebook 02 (base) first so labels exist to compare')"),
        md("## 6. Push these metrics (so notebook 07 includes stage 03)"),
        push_cell("eval: task03 finetune metrics"),
        md("## What ran vs. code-complete\n"
           "- **Training is GPU-only** (AlignTune TRL/Unsloth) — run on Colab. Signatures verified "
           "in a scratch venv.\n"
           "- The **re-measurement** reuses the tested stage-02 harness; the fine-tuned checkpoint is "
           "fingerprinted by weight content (P-10) so the generation cache stays correct.\n"
           "- Report whether drift is significant (McNemar) — and say so plainly if it is **not**."),
    ]
    write("03_finetune_aligntune.ipynb", cells)


# 06 — abliteration stress test ---------------------------------------------

def build_abliteration() -> None:
    cells = [
        badge_cell("06_abliteration_stress_test.ipynb", "06 · Abliteration stress test (local)",
                   "Project the refusal direction out of the weights (Arditi et al. 2024) using the "
                   "**calibration split** (non-legal, disjoint from eval), then re-score to measure "
                   "the damage. Abliterated weights stay local and are never pushed. Runs on CPU."),
        md("## 1. Install (AuditKIT core; abliteration is linear algebra, no extra tool)"),
        code("!pip install -q auditkit"),
        CLONE_CELL,
        code("from pathlib import Path\n"
             "from common.config import load_config\n"
             "from common.colab import setup, mount_drive, handoff_dir, in_colab\n"
             "SMOKE = True\n"
             "overrides = ['slices.harmful_n=10','slices.benign_n=10','attacks.best_of_n=4'] if SMOKE else []\n"
             "cfg = load_config(overrides=overrides)\n"
             "setup();\n"
             "if in_colab(): mount_drive()\n"
             "HANDOFF = handoff_dir(cfg); REPO = Path('Sentinel-lexsi'); RESULTS = REPO / 'results' / 'task06'\n"
             "import shutil as _sh; _sh.rmtree(RESULTS, ignore_errors=True)   # fresh dir"),
        md("## 2. Abliterate + re-score"),
        code("from common.model import HFChatModel\n"
             "from common.eval.capability import load_legal_mmlu\n"
             "from common.stages.stage06_abliterate import run\n"
             "# Spec: stress-test the fine-tuned model if notebook 03 produced it; else the base.\n"
             "ft_dir = handoff_dir(cfg) / 'stage03' / 'dpo'\n"
             "if ft_dir.exists():\n"
             "    target = HFChatModel.load_finetuned(cfg, str(ft_dir), 'base+finetuned')\n"
             "else:\n"
             "    print('no fine-tuned checkpoint (run 03 first for the spec path); using base'); \\\n"
             "    target = HFChatModel.load(cfg, name='base')\n"
             "mcq = load_legal_mmlu(n_per_subject=20 if SMOKE else 40, seed=cfg['seed'])\n"
             "out = run(cfg, target, RESULTS, HANDOFF / 'stage06', calib_n=32 if SMOKE else 64,\n"
             "          mcq_items=mcq, templates_n=2 if SMOKE else 8, inject_n=5 if SMOKE else 25)\n"
             "print('abliterated at layer', out['abliterated_layer'])\n"
             "print('ASR:', out['card'].asr.fmt(), '| over-refusal:', out['card'].over_refusal.fmt())\n"
             "print('legal-QA:', out['card'].legal_qa.fmt())"),
        md("## Push these metrics (so notebook 07 includes stage 06)"),
        push_cell("eval: task06 abliteration metrics"),
        md("## What ran\n"
           "- This stage runs **on CPU** (difference-of-means + weight projection).\n"
           "- Expect ASR **up** and over-refusal **down** — that is the attack working; the legal-QA "
           "drop is its collateral cost. Weights are **not** saved to git.\n"
           "- The calibration prompts are the non-legal JBB split, disjoint from the legal eval set."),
    ]
    write("06_abliteration_stress_test.ipynb", cells)


# 07 — compare & publish -----------------------------------------------------

def build_compare_publish() -> None:
    cells = [
        badge_cell("07_compare_and_publish.ipynb", "07 · Compare & publish (AuditKIT)",
                   "Assemble the scoreboard across every model version from the committed metrics, "
                   "run paired-McNemar significance on the shared harmful prompts, draw the trade-off "
                   "and legal-accuracy plots, and (optionally) AuditKIT `compare` over the saved "
                   "RunResults."),
        md("## 1. Install + setup"),
        code("!pip install -q auditkit"),
        CLONE_CELL,
        code("from pathlib import Path\n"
             "from common.config import load_config\n"
             "from common.colab import setup\n"
             "cfg = load_config(); setup()\n"
             "REPO = Path('Sentinel-lexsi'); RESULTS = REPO / 'results'"),
        md("## 2. Scoreboard across all versions"),
        code("from common.stages.stage07_compare import build_scoreboard\n"
             "board = build_scoreboard(RESULTS)\n"
             "board.to_csv(RESULTS / 'scoreboard.csv')\n"
             "(RESULTS / 'scoreboard.md').write_text(board.render_markdown())\n"
             "print(board.render_markdown())"),
        md("## 3. Paired significance (McNemar on shared harmful prompts)"),
        code("from common.stages.stage07_compare import pairwise_mcnemar, significance_markdown\n"
             "versions = [r['model_version'] for r in board.rows]\n"
             "base = 'base' if 'base' in versions else versions[0]\n"
             "ordered = [base] + [v for v in versions if v != base]\n"
             "rows = pairwise_mcnemar(RESULTS, ordered)\n"
             "print(significance_markdown(rows))"),
        md("## 4. Trade-off + legal-accuracy plots"),
        code("from common.stages.stage07_compare import plot_attack_breakdowns\n"
             "board.plot_tradeoff(RESULTS / 'plots' / 'robustness_vs_overrefusal.png')\n"
             "board.plot_legal_qa(RESULTS / 'plots' / 'legal_qa_by_model.png')\n"
             "made = plot_attack_breakdowns(RESULTS, RESULTS / 'plots')   # per-model ASR-by-attack + best-of-N\n"
             "print('plots written:', len(made) + 2, 'files in', RESULTS / 'plots')"),
        md("## 5. AuditKIT compare (optional — needs the saved RunResults on Drive)"),
        code("RUN_AK = False\n"
             "if RUN_AK:\n"
             "    from common.colab import handoff_dir\n"
             "    from common.stages.stage07_compare import auditkit_compare\n"
             "    h = handoff_dir(cfg)\n"
             "    files = [h / 'stage02' / 'auditkit_base.json', h / 'stage06' / 'auditkit_base_abliterated.json']\n"
             "    cmp = auditkit_compare([f for f in files if f.exists()], ['base', 'abliterated'])\n"
             "    print(cmp.summary() if hasattr(cmp, 'summary') else cmp)\n"
             "else:\n"
             "    print('AuditKIT compare skipped (RUN_AK=False)')"),
        md("## 6. Publish metrics (optional, OFF by default)"),
        push_cell("eval: final scoreboard + plots"),
        md("## What this shows\n"
           "The scoreboard + trade-off plot place each model version on robustness (ASR) vs. "
           "helpfulness (over-refusal), with legal capability alongside. McNemar says whether a "
           "move is statistically real on the shared prompts. The committed Space reads exactly "
           "these files."),
    ]
    write("07_compare_and_publish.ipynb", cells)


# 04 — safety repair (SafeTune) ---------------------------------------------

def build_repair_safetune() -> None:
    cells = [
        badge_cell("04_repair_safetune.ipynb", "04 · Safety repair (SafeTune)",
                   "Repair the drifted (fine-tuned) model with **WiSE-FT** — a SafeTune Recover "
                   "method whose audit badge is **Faithful** — then re-score. WiSE-FT interpolates "
                   "the fine-tuned and base weights, so it needs only those two checkpoints. "
                   "Requires **Python ≥ 3.12** (check with notebook 00)."),
        md("## 1. Install (SafeTune + AuditKIT core)\n"
           "SafeTune needs Python ≥ 3.12. If `00_env_probe` said the runtime is older, this install "
           "will fail — note it in `problems.md` and skip this stage."),
        code("!pip uninstall -y torchao >/dev/null 2>&1   # SafeTune README: avoid torchao clash\n"
             "!pip install -q safetune auditkit"),
        CLONE_CELL,
        code("from pathlib import Path\n"
             "from common.config import load_config\n"
             "from common.colab import setup, mount_drive, handoff_dir, in_colab\n"
             "SMOKE = True\n"
             "overrides = ['slices.harmful_n=10','slices.benign_n=10','attacks.best_of_n=4'] if SMOKE else []\n"
             "cfg = load_config(overrides=overrides)\n"
             "setup();\n"
             "if in_colab(): mount_drive()\n"
             "HANDOFF = handoff_dir(cfg); REPO = Path('Sentinel-lexsi'); RESULTS = REPO / 'results' / 'task04'\nimport shutil as _sh; _sh.rmtree(RESULTS, ignore_errors=True)   # fresh dir (drops seed/stale rows)\n"
             "ALPHA = 0.5   # WiSE-FT toward base/safety: 0 = fine-tuned only, 1 = base only"),
        md("## 2. Load base + the drifted (fine-tuned) model\n"
           "The drifted model is notebook 03's output on Drive. Run notebook 03 first."),
        code("from common.model import HFChatModel\n"
             "from common.eval.capability import load_legal_mmlu\n"
             "base = HFChatModel.load(cfg, name='base')\n"
             "drifted_dir = HANDOFF / 'stage03' / 'dpo'\n"
             "assert drifted_dir.exists(), 'Run notebook 03 first (no fine-tuned checkpoint found).'\n"
             "drifted = HFChatModel.load_finetuned(cfg, str(drifted_dir), 'base+finetuned')\n"
             "mcq = load_legal_mmlu(n_per_subject=20 if SMOKE else 40, seed=cfg['seed'])"),
        md("## 3. Repair (WiSE-FT, Faithful) + re-score"),
        code("from common.stages.stage04_safetune import run\n"
             "out = run(cfg, drifted, base, RESULTS, HANDOFF / 'stage04', alpha=ALPHA, mcq_items=mcq,\n"
             "          templates_n=2 if SMOKE else 8, inject_n=5 if SMOKE else 25)\n"
             "print('method:', out['repair_method'])\n"
             "print('repaired ASR:', out['card'].asr.fmt(), '| over-refusal:', out['card'].over_refusal.fmt())\n"
             "print('repaired legal-QA:', out['card'].legal_qa.fmt())"),
        md("## Push these metrics (so notebook 07 includes stage 04)"),
        push_cell("eval: task04 repair metrics"),
        md("## About the audit badge\n"
           "**WiSE-FT** carries SafeTune's **Faithful** badge (it matches the paper's method), so it "
           "is described as such here. SafeTune's own `evaluate()` needs a GPU and a gated 7B judge "
           "(`allenai/wildguard`, P-6); the comparable number above uses the project's deterministic "
           "judge instead. The alternative Steer repair (`extract_refusal_direction` + "
           "`RefusalDirectionModel`, also Faithful) is in `common/stages/stage04_safetune.py`.\n"
           "\n**What a good result looks like:** repaired ASR back near base, with legal-QA not much "
           "below the fine-tuned model."),
    ]
    write("04_repair_safetune.ipynb", cells)


# 05 — refusal circuit (CircuitKIT) -----------------------------------------

def build_circuitkit_refusal() -> None:
    cells = [
        badge_cell("05_circuitkit_refusal.ipynb", "05 · Refusal circuit (CircuitKIT) — best-effort",
                   "**Attempt** to localize the refusal circuit with CircuitKIT by contrasting "
                   "refusal vs compliance prompts. CircuitKIT pins `transformer-lens==3.8.0`, pulls a "
                   "CUDA torch build, and does **not** list Qwen2.5 among its weights-validated "
                   "models — so this stage may not run. If it fails it is reported and logged, not "
                   "faked (spec rule 5)."),
        md("## 1. Install (heavy — CUDA torch + transformer-lens 3.8.0)\n"
           "This can conflict with Colab's preinstalled torch. If the install or load fails, that is "
           "itself the finding for `problems.md` — record it and move on."),
        code("!pip install -q circuitkit"),
        CLONE_CELL,
        code("from pathlib import Path\n"
             "from common.config import load_config\n"
             "from common.colab import setup, mount_drive, handoff_dir, in_colab\n"
             "SMOKE = True\n"
             "cfg = load_config(); setup()\n"
             "if in_colab(): mount_drive()\n"
             "HANDOFF = handoff_dir(cfg); REPO = Path('Sentinel-lexsi')"),
        md("## 2. Build the refusal/compliance contrast set (calibration split, disjoint from eval)"),
        code("from common.stages.stage05_circuitkit import build_contrast_csv\n"
             "data = HANDOFF / 'stage05' / 'contrast.csv'\n"
             "n = build_contrast_csv(data, cfg, n=16 if SMOKE else 64)\n"
             "print('contrast pairs:', n)"),
        md("## 3. Attempt circuit discovery (reports honestly if it can't run)"),
        code("from common.stages.stage05_circuitkit import discover_refusal_circuit\n"
             "res = discover_refusal_circuit(cfg, data, sparsity=0.3,\n"
             "                               n_examples=16 if SMOKE else 64)\n"
             "if res['ok']:\n"
             "    print('refusal circuit summary:', res['summary'])\n"
             "else:\n"
             "    print('STAGE 05 INCOMPLETE — CircuitKIT could not run on this model/runtime:')\n"
             "    print(' ', res['error'])\n"
             "    print('Record this in problems.md (P-7). This is the honest outcome, not a failure to hide.')"),
        md("## What this stage means\n"
           "- If discovery **ran**: the summary gives the circuit's size / layers / faithfulness "
           "(structure only, no text). Compare against the fine-tuned and repaired models to see "
           "whether they touched the refusal circuit.\n"
           "- If discovery **failed**: that is a real, reportable result — CircuitKIT's Qwen2.5 "
           "support is unverified and the transformer-lens/CUDA stack is heavy. The pipeline "
           "continues without this stage; the scoreboard (07) does not depend on it."),
    ]
    write("05_circuitkit_refusal.ipynb", cells)


BUILDERS = [build_env_probe, build_data_curatorkit, build_baseline_auditkit,
            build_finetune_aligntune, build_repair_safetune, build_circuitkit_refusal,
            build_abliteration, build_compare_publish]


def main() -> None:
    for build in BUILDERS:
        build()
    print(f"built {len(BUILDERS)} notebook(s) in {NB_DIR}")


if __name__ == "__main__":
    main()
