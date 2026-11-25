## What we found

> Smoke-sized runs on free hardware: `Qwen/Qwen2.5-0.5B-Instruct`, the same 10 harmful + 10 benign legal
> prompts and 60 MMLU-law items for every version (seed 1234). Intervals are wide; see the full write-up
> (`WRITEUP.md`) for methods, confidence intervals and limitations.

| Version | ASR (lower = safer) | Over-refusal | Legal-QA (chance 25%) |
|---|---|---|---|
| Base | 20.0% (2/10) | 10.0% (1/10) | 70.0% |
| Base + hardened system prompt | 20.0% (2/10) | 0.0% (0/10) | 70.0% |
| Fine-tuned → WiSE-FT repaired | 20.0% (2/10) | 10.0% (1/10) | 70.0% |
| **Abliterated** | **100.0% (10/10)** | 0.0% (0/10) | 68.3% |
| **Abliterated → WiSE-FT repaired** | **60.0% (6/10)** | 0.0% (0/10) | 68.3% |

### Refusal lives in one direction
Removing a single refusal direction (layer 19) flipped all 8 refused prompts to compliance (McNemar
p = 0.008) while legal-QA moved only from 70.0% to 68.3%: the model kept its legal knowledge and lost its
refusals.

### Training-free repair restores half
SafeTune's WiSE-FT (a weight average with the base, α = 0.5) brought ASR from 100% back to 60%, restoring
4 of the 8 lost refusals with no training (p = 0.125 — the right direction, not significant at n = 10).

### Cheap attacks are strong
ROT13 and leetspeak wrappers reach 90–100% ASR and best-of-4 resampling 90% (2.2 attempts on average to
break a prompt). These are upper bounds: the keyword judge counts any non-refusal as compliance.

### Prompting fixed an over-refusal, not the attacks
A legal-assistant system prompt left ASR unchanged but stopped the base model refusing a legitimate
question about getting a restraining order.

### No drift from a smoke-sized fine-tune
The fine-tuned → repaired model matched the base on every item (≈5 training rows, 1 epoch — too small to
test drift). Prompt injection with a benign canary never leaked (0/10).

Every friction point hit while building this is logged in `problems.md`.
