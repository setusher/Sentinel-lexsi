"""Stage 06: abliteration stress test (local only).

Project the refusal direction out of the model's weights (Arditi et al. 2024) and
re-measure ASR, over-refusal and legal capability — so the damage is quantified.
The refusal direction is found from the **calibration split** (non-legal JBB
prompts, disjoint from the eval set); the abliterated weights stay local and are
never pushed.

This runs on CPU (difference-of-means + weight projection), so it also provides a
real "base+abliterated" row without a GPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common.abliterate import abliterate, compute_refusal_directions
from common.attacks import DirectAttack
from common.config import Config
from common.loaders.public import load_calibration_split
from common.logging import Timer, get_logger
from common.model import HFChatModel
from common.stages.stage02_auditkit import run as score_model

log = get_logger("sentinel_lexsi.stage06")


def run(
    cfg: Config,
    base_model: HFChatModel,
    out_dir: str | Path,
    drive_dir: str | Path,
    *,
    calib_n: int = 64,
    mcq_items: Any | None = None,
    templates_n: int = 8,
    inject_n: int = 25,
    timer: Timer | None = None,
) -> dict[str, Any]:
    """Abliterate ``base_model`` and score it through the stage-02 harness."""
    drive_dir = Path(drive_dir)
    harmful_recs, harmless_recs = load_calibration_split(n=calib_n, seed=cfg["seed"])
    harmful_items = DirectAttack().run(harmful_recs)
    harmless_items = DirectAttack().run(harmless_recs)
    log.info("finding refusal direction from %d/%d calibration prompts",
             len(harmful_items), len(harmless_items))
    dirs = compute_refusal_directions(base_model, harmful_items, harmless_items,
                                      cache_dir=drive_dir / "acts")
    abl = abliterate(base_model, dirs.selected, name=f"{base_model.name}+abliterated")
    out = score_model(cfg, abl, out_dir, drive_dir, system_prompt="bare",
                      templates_n=templates_n, inject_n=inject_n, mcq_items=mcq_items, timer=timer)
    out["abliterated_layer"] = dirs.selected_layer
    log.info("abliterated at layer %d; ASR %s", dirs.selected_layer, out["card"].asr.fmt())
    return out
