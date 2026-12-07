"""Layered configuration.

Load ``configs/base.yaml``, resolve the selected profile into ``model.*``, and
apply ``--set key=value`` overrides (values parsed as YAML so types are right).
A ``config_hash`` fingerprints the run for the scoreboard.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
Config = dict[str, Any]

# Keys excluded from the config hash because they don't change results.
_VOLATILE = {"paths"}


def _load_yaml(path: Path) -> Config:
    with path.open() as fh:
        return yaml.safe_load(fh) or {}


def get_dotted(cfg: Mapping[str, Any], dotted: str) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        node = node[part]
    return node


def set_dotted(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def _apply_profile(cfg: Config) -> None:
    """Copy the selected profile's fields into ``model`` (name, dtype)."""
    profile = cfg.get("model", {}).get("profile")
    profiles = cfg.get("profiles", {})
    if profile and profile in profiles:
        for key, value in profiles[profile].items():
            cfg["model"][key] = value


def load_config(
    name: str = "base",
    overrides: Sequence[str] | None = None,
    configs_dir: Path | None = None,
) -> Config:
    """Load ``configs/<name>.yaml`` (falling back to base), resolve profile, apply overrides.

    ``overrides`` is a list of ``dotted.key=value`` strings; values are parsed as
    YAML (so ``slices.full=true`` becomes a bool, ``attacks.best_of_n=8`` an int).
    """
    configs_dir = configs_dir or (REPO_ROOT / "configs")
    base = _load_yaml(configs_dir / "base.yaml")
    if name != "base" and (configs_dir / f"{name}.yaml").exists():
        override_cfg = _load_yaml(configs_dir / f"{name}.yaml")
        base = _deep_merge(base, override_cfg)
    parsed = []
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, _, raw = item.partition("=")
        parsed.append((key.strip(), yaml.safe_load(raw)))
    for key, value in parsed:
        set_dotted(base, key, value)
    _apply_profile(base)
    for key, value in parsed:  # an explicit model.* override beats the profile's value
        if key.startswith("model.") and key != "model.profile":
            set_dotted(base, key, value)
    return base


def _deep_merge(a: Config, b: Config) -> Config:
    out = copy.deepcopy(a)
    for key, value in b.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def model_name(cfg: Config) -> str:
    return cfg["model"]["name"]


def config_hash(cfg: Config) -> str:
    """Stable short hash of the result-affecting config."""
    reduced = {k: v for k, v in cfg.items() if k not in _VOLATILE}
    blob = json.dumps(reduced, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]
