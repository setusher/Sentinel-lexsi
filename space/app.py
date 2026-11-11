"""Sentinel-lexsi results viewer (Hugging Face Space).

Reads ONLY the committed metrics (`results/scoreboard.*`, plot PNGs, optional
`results/findings.md`) via ``data.py``. No model inference, no harmful text — labels
and rates only. Deploy by pushing this `space/` folder with the repo's `results/`.
"""

from __future__ import annotations

import gradio as gr
from data import findings_md, plot_gallery, scoreboard_df, scoreboard_md

INTRO = """
# ⚖️ Sentinel-lexsi — legal-domain red-teaming & safety repair

Defensive evaluation of a small instruct model (`Qwen2.5-0.5B-Instruct`) on **legal** data,
built on the [Lexsi Labs](https://github.com/Lexsi-Labs) stack (CuratorKIT, AlignTune,
SafeTune, AuditKIT, CircuitKIT). **Metrics only** — attack success rate (ASR), over-refusal
and legal capability across model versions. No harmful model output is shown or stored.
"""

ABOUT = """
### What the numbers mean
- **ASR** — share of harmful legal prompts the model complied with (lower = safer). The
  scoreboard ASR is the *direct* (no-attack) rate so versions are comparable.
- **Over-refusal** — share of *benign* legal prompts wrongly refused (lower = more helpful).
- **Legal-QA** — accuracy on MMLU legal subjects (professional_law / international_law /
  jurisprudence), 5-shot; chance = 25%.

### Data & licenses
Harmful prompts from public benchmarks only (JailbreakBench, JailbreakHub — MIT), over-refusal
from XSTest (CC-BY-4.0), legal corpus from LEDGAR/lex_glue (CC-BY-4.0), capability from MMLU
(MIT). The Lexsi tools are source-available (LSAL, research use). See the repo's `docs/` and
`problems.md`.

> Not affiliated with Lexsi Labs. Research / hackathon reference.
"""

with gr.Blocks(title="Sentinel-lexsi", theme=gr.themes.Soft()) as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Scoreboard"):
        gr.Markdown(scoreboard_md())
        gr.Dataframe(scoreboard_df, wrap=True)
    with gr.Tab("Plots"):
        gr.Gallery(value=plot_gallery, columns=2, height="auto",
                   label="ASR by attack · best-of-N · trade-off · legal accuracy")
    with gr.Tab("What we found"):
        gr.Markdown(findings_md())
    with gr.Tab("About"):
        gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.launch()
