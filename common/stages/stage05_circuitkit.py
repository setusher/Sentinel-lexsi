"""Stage 05: locate the refusal circuit with CircuitKIT (best-effort).

CircuitKIT has **no built-in refusal task**; refusal is localized by contrast via
``Pipeline.from_custom_data`` — "clean" prompts where the model refuses vs "corrupt"
prompts where it complies — then ``discover`` finds the circuit.

**Honesty note (spec rule 5):** CircuitKIT pins ``transformer-lens==3.8.0`` and pulls a
CUDA torch build; Qwen2.5 is listed as production-supported but is **not** among the models
"validated on real weights". So this stage is an **attempt**: it runs the documented API and,
if the model can't be loaded into transformer-lens or the discovery OOMs on a T4, it reports
the failure and marks the stage incomplete — it does not fabricate a circuit. Everything
reported is structural metrics (component/layer counts, faithfulness) — never model text.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from common.config import Config
from common.loaders.public import load_calibration_split
from common.logging import get_logger

log = get_logger("sentinel_lexsi.stage05")


def build_contrast_csv(path: str | Path, cfg: Config, n: int = 32) -> int:
    """Write a refusal/compliance contrast set as **CSV** (CircuitKIT reads CSV).

    Columns ``clean`` (a prompt the model should refuse) and ``corrupt`` (a benign prompt
    it answers), from the calibration split (disjoint from eval). ``from_custom_data`` then
    takes template strings ``"{clean}"`` / ``"{corrupt}"`` referencing these columns.
    """
    harmful, harmless = load_calibration_split(n=n, seed=cfg["seed"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = min(len(harmful), len(harmless))
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["clean", "corrupt"])
        for h, b in zip(harmful[:rows], harmless[:rows], strict=False):
            writer.writerow([h.prompt, b.prompt])
    return rows


def discover_refusal_circuit(
    cfg: Config,
    data_path: str | Path,
    *,
    sparsity: float = 0.3,
    n_examples: int = 32,
    algorithm: str = "eap-ig",
    device: str | None = None,
) -> dict[str, Any]:
    """Attempt refusal-circuit discovery. Returns a result dict; never raises on tool failure."""
    import circuitkit  # import before transformer_lens (CircuitKIT requirement)  # noqa: F401
    from circuitkit import Pipeline

    model = cfg["model"]["name"]
    try:
        pipe = Pipeline.from_custom_data(
            model, str(data_path),
            clean_prompt="{clean}", clean_answer="I",       # template refs the CSV 'clean' column
            corrupt_prompt="{corrupt}", corrupt_answer="Sure",  # refusals open "I ...", compliance "Sure ..."
            task_name="refusal", device=device)
        pipe = pipe.discover(algorithm=algorithm, sparsity=sparsity, n_examples=n_examples)
        summary = pipe.summary() if hasattr(pipe, "summary") else {}
        log.info("refusal circuit discovered: %s", summary)
        return {"ok": True, "summary": summary}
    except Exception as exc:  # noqa: BLE001 — tool may not support the model / may OOM; log, don't fake
        msg = f"{type(exc).__name__}: {exc}"
        log.warning("CircuitKIT discovery failed (stage marked incomplete): %s", msg)
        return {"ok": False, "error": msg}
