"""Deterministic seeding so runs reproduce."""

from __future__ import annotations

import hashlib
import os
import random


def derive_seed(base: int, *parts: str) -> int:
    """A stable 32-bit seed from a base seed and arbitrary string parts."""
    blob = "|".join([str(base), *parts]).encode()
    return int.from_bytes(hashlib.sha256(blob).digest()[:4], "big")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and (if present) torch. Torch is imported lazily."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass
