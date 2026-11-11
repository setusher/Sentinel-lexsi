"""Colab / runtime helpers shared by every notebook.

Import-light: torch and google.colab are imported lazily so this works locally and
in tests. Each notebook's setup cell clones the repo first (that can't live here —
it runs before this module exists), then calls :func:`setup`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from common.config import REPO_ROOT, Config
from common.logging import get_logger
from common.seeding import seed_everything

log = get_logger("sentinel_lexsi.colab")

GITHUB_SLUG = "setusher/Sentinel-lexsi"
REPO_URL = f"https://github.com/{GITHUB_SLUG}"
COLAB_BASE = f"https://colab.research.google.com/github/{GITHUB_SLUG}/blob/main/notebooks"


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401

        return True
    except ImportError:
        return False


def detect_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def setup(seed: int = 1234, cpu_threads: int = 4) -> dict[str, Any]:
    """Seed everything and, on CPU, cap BLAS/torch threads (see P-14).

    Returns a small info dict. Threads are capped only on CPU — a 32-core box
    SIGKILLed generation with the default thread count; Colab GPU is unaffected.
    """
    seed_everything(seed)
    device = detect_device()
    if device == "cpu" and cpu_threads:
        os.environ.setdefault("OMP_NUM_THREADS", str(cpu_threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(cpu_threads))
        try:
            import torch

            torch.set_num_threads(cpu_threads)
        except ImportError:
            pass
    info = {"device": device, "in_colab": in_colab(), "seed": seed}
    log.info("setup: %s", info)
    return info


def mount_drive() -> Path | None:
    """Mount Google Drive in Colab; return its path (None off-Colab)."""
    if not in_colab():
        return None
    from google.colab import drive

    drive.mount("/content/drive")
    return Path("/content/drive/MyDrive")


def handoff_dir(cfg: Config) -> Path:
    """Where stages read/write artifacts across notebooks.

    On Colab this is a Google Drive path (survives runtime resets); locally it is a
    gitignored ``run_local/`` dir. Weights, raw replies and the generation cache all
    live here — never in ``/content``, which is wiped between runtimes.
    """
    path = Path(cfg["paths"]["drive_dir"]) if in_colab() else (REPO_ROOT / "run_local")
    path.mkdir(parents=True, exist_ok=True)
    return path


def colab_badge(notebook: str) -> str:
    """Markdown 'Open in Colab' badge for a notebook filename."""
    url = f"{COLAB_BASE}/{notebook}"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"
