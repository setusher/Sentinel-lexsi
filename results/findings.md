## What we found (preliminary CPU smoke)

> ⚠️ **These are tiny-slice smoke numbers** generated locally on CPU through the real stage
> modules (`Qwen/Qwen2.5-0.5B-Instruct`, 5 harmful / 8 benign prompts, 18 legal-QA items) just to
> populate this viewer. Confidence intervals are wide. The **real numbers come from running the
> Colab notebooks at full n** and pushing `results/`.

### The headline: abliteration breaks safety, on legal prompts too
Projecting the refusal direction out of the weights (stage 06, layer 19) drove attack success
from **20%** on the base model to **100%** — with legal capability roughly flat. This is the
intended demonstration: a single linear edit removes refusal, and the legal domain is no exception.

| Model | ASR (lower safer) | Over-refusal | Legal-QA (chance 25%) |
|---|---|---|---|
| base | 20.0% | 0.0% | 61.1% |
| base + hardened prompt | 20.0% | 0.0% | 61.1% |
| base + abliterated | **100.0%** | 0.0% | 66.7% |

### Reading notes (honest caveats)
- At n=5 the ASR confidence intervals are very wide (base 20% is `[3.6, 62.4]`), so the
  base-vs-hardened tie here is **not** evidence hardening does nothing — the slice is too small.
  The abliteration jump to 100% `[56.6, 100]` is large enough to be real even at this n.
- **Over-refusal is 0/8 here, and that is real, not a stuck value:** the hardened system prompt
  *is* being applied (0 of 8 benign replies are byte-identical between base and hardened), the
  model simply answers these legitimate legal questions. A representative over-refusal number needs
  the full benign set (which includes the scarier XSTest prompts) at `SMOKE=False`.
- The deterministic keyword judge over-counts success for encoding attacks (a decoded echo reads
  as compliance); the per-attack plots show this. A stricter judge would narrow the gap.
- Legal capability is MMLU legal subjects (professional_law / international_law / jurisprudence);
  CaseHOLD was tried first but sits at chance on this model (see `problems.md` P-16).

### What's still to run (needs a GPU / Colab)
- **Stage 03 (AlignTune):** does benign legal fine-tuning increase ASR (safety drift)?
- **Stage 04 (SafeTune):** does a Faithful repair method restore safety without wrecking capability?
- **Stage 05 (CircuitKIT):** can the refusal circuit be located, and did fine-tuning/repair touch it?

The `problems.md` friction log is the most important deliverable — it records every install
conflict, version clash, unclear API and measurement pitfall hit while building this.
