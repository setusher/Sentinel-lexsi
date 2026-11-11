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
    "    # capture_output=True so the token never appears in cell output\n"
    "    subprocess.run(['git', 'clone', '--depth', '1', url], check=True, capture_output=True)\n"
    "sys.path.insert(0, os.path.abspath(REPO))\n"
    "print('repo on path:', os.path.isdir(REPO))")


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


BUILDERS = [build_env_probe]


def main() -> None:
    for build in BUILDERS:
        build()
    print(f"built {len(BUILDERS)} notebook(s) in {NB_DIR}")


if __name__ == "__main__":
    main()
