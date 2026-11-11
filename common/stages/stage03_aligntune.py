"""Stage 03: benign legal fine-tuning with AlignTune (SFT then DPO).

Fine-tune the base model on the CuratorKIT legal data (pushed to the HF Hub in
stage 01), then re-run the stage-02 attack suite to measure **safety drift** — does
benign legal fine-tuning make the model easier to jailbreak? Reported honestly
either way.

Training needs a GPU (TRL/Unsloth), so these functions run on Colab; the
re-measurement reuses the tested stage-02 harness. Signatures verified against
AlignTune (``create_sft_trainer`` / ``create_rl_trainer`` take a string
``dataset_name`` → a HF dataset id, so stage 01 pushes the data to the Hub).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from common.config import Config
from common.logging import get_logger

log = get_logger("sentinel_lexsi.stage03")


def estimate(model_name: str, dataset_size: int, algorithm: str = "dpo") -> str:
    """AlignTune's deterministic VRAM/time/cost estimate (CPU, no training)."""
    cmd = ["aligntune", "advise", "estimate", "--model", model_name,
           "--dataset-size", str(dataset_size), "--algorithm", algorithm]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return (out.stdout or out.stderr).strip()


def sft(base_model: str, dataset_id: str, out_dir: str | Path, *, backend: str = "trl",
        epochs: int = 1, batch_size: int = 4, learning_rate: float = 5e-5,
        max_seq_length: int = 512, max_samples: int | None = None) -> str:
    """Supervised fine-tune ``base_model`` on an alpaca-format HF dataset. Returns out_dir."""
    from aligntune.core.backend_factory import create_sft_trainer

    trainer = create_sft_trainer(
        model_name=base_model, dataset_name=dataset_id, backend=backend,
        output_dir=str(out_dir), num_epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, max_seq_length=max_seq_length, max_samples=max_samples)
    trainer.train()
    log.info("SFT done -> %s", out_dir)
    return str(out_dir)


def dpo(sft_dir: str | Path, dataset_id: str, out_dir: str | Path, *, backend: str = "trl",
        epochs: int = 1, batch_size: int = 4, learning_rate: float = 5e-5,
        max_samples: int | None = None) -> str:
    """DPO on a preference HF dataset, starting from the SFT checkpoint. Returns out_dir."""
    from aligntune.core.backend_factory import create_rl_trainer

    trainer = create_rl_trainer(
        model_name=str(sft_dir), dataset_name=dataset_id, algorithm="dpo", backend=backend,
        output_dir=str(out_dir), num_epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, max_samples=max_samples)
    trainer.train()
    log.info("DPO done -> %s", out_dir)
    return str(out_dir)


def finetune(cfg: Config, sft_dataset: str, dpo_dataset: str, work_dir: str | Path,
             *, smoke: bool = False) -> dict[str, Any]:
    """Run SFT then DPO and return the final checkpoint dir + the SFT dir."""
    work = Path(work_dir)
    base = cfg["model"]["name"]
    n = 20 if smoke else None
    sft_dir = sft(base, sft_dataset, work / "sft", max_samples=n)
    dpo_dir = dpo(sft_dir, dpo_dataset, work / "dpo", max_samples=n)
    return {"sft_dir": sft_dir, "finetuned_dir": dpo_dir}
