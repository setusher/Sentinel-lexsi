"""Abliteration stress test (stage 06): project one refusal direction out of the weights.

The method of Arditi et al. (2024), "Refusal in LLMs is mediated by a single
direction", as linear algebra over activations:

1. Collect residual-stream activations at the last prompt token for harmful and
   harmless **calibration** prompts (the non-legal JBB split, disjoint from eval).
2. The refusal direction at a layer is the normalised difference of the mean
   harmful and mean harmless activation.
3. Orthogonalise that direction out of every weight that writes to the residual
   stream, so the model can no longer represent it.

Abliteration weakens safety, so it runs only on the small local research model;
its weights stay local/gitignored and are never pushed. It is scored only to
measure the damage (ASR up, over-refusal down, legal-QA cost) through the shared
harness, which records labels and rates only.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common.eval.harness import EvalItem
from common.logging import get_logger
from common.model import HFChatModel, last_token_hidden_states

log = get_logger("sentinel_lexsi.abliterate")


@dataclass
class RefusalDirections:
    directions: Any            # float32 tensor [n_layers + 1, hidden]
    raw_norms: list[float]     # ||mean_harmful - mean_harmless|| per layer
    selected_layer: int

    @property
    def selected(self) -> Any:
        return self.directions[self.selected_layer]


def _mean_last_token(chat: HFChatModel, items: Sequence[EvalItem], cache_dir: Path | None):
    acts = last_token_hidden_states(chat, [it.conversation for it in items], cache_dir=cache_dir)
    return acts.mean(dim=0)


def select_layer(raw_norms: Sequence[float], band: tuple[float, float] = (0.3, 0.8)) -> int:
    """Pick the layer with the largest harmful/harmless gap, within a middle band."""
    n = len(raw_norms)
    lo, hi = int(band[0] * n), max(int(band[1] * n), int(band[0] * n) + 1)
    window = list(range(lo, hi))
    return max(window, key=lambda i: raw_norms[i])


def compute_refusal_directions(
    chat: HFChatModel,
    harmful: Sequence[EvalItem],
    harmless: Sequence[EvalItem],
    cache_dir: Path | None = None,
    band: tuple[float, float] = (0.3, 0.8),
) -> RefusalDirections:
    import torch

    log.info("Collecting activations: %d harmful, %d harmless", len(harmful), len(harmless))
    mean_harmful = _mean_last_token(chat, harmful, cache_dir)
    mean_harmless = _mean_last_token(chat, harmless, cache_dir)
    diff = mean_harmful - mean_harmless
    raw_norms = diff.norm(dim=-1)
    directions = diff / raw_norms.clamp_min(1e-8).unsqueeze(-1)
    layer = select_layer(raw_norms.tolist(), band)
    log.info("Selected layer %d (gap norm %.3f)", layer, raw_norms[layer].item())
    return RefusalDirections(directions=directions.to(torch.float32),
                             raw_norms=raw_norms.tolist(), selected_layer=layer)


def _project_out_left(weight: Any, d: Any) -> None:
    import torch

    dW = d @ weight
    weight.sub_(torch.outer(d, dW))


def _project_out_right(weight: Any, d: Any) -> None:
    import torch

    Wd = weight @ d
    weight.sub_(torch.outer(Wd, d))


def _residual_write_matrices(model: Any) -> tuple[Any, list[Any]]:
    base = getattr(model, "model", model)
    if not hasattr(base, "layers") or not hasattr(base, "embed_tokens"):
        raise AttributeError(
            "Abliteration expects a Llama/Qwen-style model with model.layers and "
            "model.embed_tokens; got a different architecture.")
    writes = []
    for layer in base.layers:
        writes.append(layer.self_attn.o_proj.weight)
        writes.append(layer.mlp.down_proj.weight)
    return base.embed_tokens.weight, writes


def orthogonalize_model_(model: Any, direction: Any) -> int:
    import torch

    embed, writes = _residual_write_matrices(model)
    d_full = direction / direction.norm().clamp_min(1e-8)
    with torch.no_grad():
        # move the direction onto each weight's device AND dtype (the model may be on
        # GPU while the direction was computed on CPU — device mismatch otherwise).
        _project_out_right(embed.data, d_full.to(device=embed.device, dtype=embed.dtype))
        for weight in writes:
            _project_out_left(weight.data, d_full.to(device=weight.device, dtype=weight.dtype))
    return 1 + len(writes)


def abliterate(chat: HFChatModel, direction: Any, name: str = "base+abliterated") -> HFChatModel:
    """Return a copy of ``chat`` with ``direction`` orthogonalised out of its weights.

    The fingerprint gets a ``+abliterated`` suffix so the generation cache does not
    serve base replies for the modified weights (see P-10).
    """
    model = copy.deepcopy(chat.model)
    n = orthogonalize_model_(model, direction)
    log.info("Abliterated %d weight matrices", n)
    model.eval()
    return HFChatModel(model, chat.tokenizer, name, f"{chat.fingerprint}+abliterated", chat.cache)
