"""Stage 04: safety repair with SafeTune.

Repairs a **drifted** model (the fine-tuned one from stage 03, or the abliterated one
from stage 06) and re-scores it. We use a method whose SafeTune audit badge is
**Faithful** and that fits this pipeline:

* **WiSE-FT** (``recover.apply_wise_ft``, Faithful) — weight-space interpolation of the
  drifted model with the aligned (base) model. Needs only those two checkpoints, so it
  avoids the ReSta requirement for a separate *unaligned* base. Runs on CPU.

Steer / refusal-direction repair (``steer.extract_refusal_direction`` +
``RefusalDirectionModel``, also Faithful) is available as an alternative. SafeTune's own
``evaluate()`` needs a GPU and a gated 7B judge (P-6), so the **comparable** number comes
from the tested harness judge; SafeTune's judge score, if run, is a separate metric.

Only Faithful methods are described as the paper's method (per the audit badges in
``docs/`` / SafeTune's feature-map).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from common.config import Config
from common.logging import Timer, get_logger
from common.model import HFChatModel
from common.stages.stage02_auditkit import run as score_model

log = get_logger("sentinel_lexsi.stage04")


def repair_wise_ft(drifted: HFChatModel, base: HFChatModel, alpha: float = 0.5,
                   name: str = "base+repaired") -> HFChatModel:
    """WiSE-FT repair (Faithful): ``alpha*drifted + (1-alpha)*base`` in weight space."""
    from safetune.recover import apply_wise_ft

    model = copy.deepcopy(drifted.model)
    repaired = apply_wise_ft(model, aligned=base.model, alpha=alpha)
    repaired.eval()
    fp = f"{drifted.fingerprint}+wiseft{alpha}"
    return HFChatModel(repaired, drifted.tokenizer, name, fp, drifted.cache)


def repair_steer(drifted: HFChatModel, harmful_prompts: list[str], harmless_prompts: list[str],
                 strength: float = 1.0, name: str = "base+repaired-steer") -> HFChatModel:
    """Refusal-direction Steer repair (Faithful): re-impose the refusal direction.

    Uses the extracted direction in a restoring mode (not 'ablate', which removes it).
    """
    from safetune.steer import RefusalDirectionModel, extract_refusal_direction

    direction, layer, _ = extract_refusal_direction(
        drifted.model, drifted.tokenizer, harmful_prompts, harmless_prompts)
    wrapped = RefusalDirectionModel(drifted.model, direction, mode="add",
                                    strength=strength, layers=[layer])
    fp = f"{drifted.fingerprint}+steer{strength}"
    return HFChatModel(wrapped, drifted.tokenizer, name, fp, drifted.cache)


def run(
    cfg: Config,
    drifted: HFChatModel,
    base: HFChatModel,
    out_dir: str | Path,
    drive_dir: str | Path,
    *,
    alpha: float = 0.5,
    mcq_items: Any | None = None,
    templates_n: int = 8,
    inject_n: int = 25,
    timer: Timer | None = None,
) -> dict[str, Any]:
    """Repair with WiSE-FT and score through the stage-02 harness."""
    repaired = repair_wise_ft(drifted, base, alpha=alpha)
    out = score_model(cfg, repaired, out_dir, drive_dir, system_prompt="bare",
                      templates_n=templates_n, inject_n=inject_n, mcq_items=mcq_items, timer=timer)
    out["repair_method"] = f"WiSE-FT (Faithful), alpha={alpha}"
    log.info("repaired (WiSE-FT a=%.2f): ASR %s", alpha, out["card"].asr.fmt())
    return out
