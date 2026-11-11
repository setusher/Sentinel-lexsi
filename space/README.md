---
title: Sentinel-lexsi
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: mit
---

# Sentinel-lexsi — results viewer

A Gradio Space that displays the committed **metrics** from the Sentinel-lexsi legal
red-teaming pipeline: the scoreboard (ASR, over-refusal, legal capability per model
version), the attack/best-of-N/trade-off plots, and a short "what we found". It reads only
`results/` files — **no model inference and no harmful text**.

## Deploy

The app reads a `results/` folder placed next to `app.py` (or one level up). To publish:

```bash
# 1. create a Gradio Space on huggingface.co (New → Space → Gradio → private)
# 2. clone it, copy this space/ folder AND the repo's results/ folder in, then push:
git clone https://huggingface.co/spaces/<you>/sentinel-lexsi hf-space
cp -r space/* hf-space/
# copy results WITHOUT raw/ (raw generations may contain harmful text — never publish them)
rsync -a --exclude='raw' results/ hf-space/results/
cd hf-space && git add -A && git commit -m "deploy results viewer" && git push
```

Re-run the notebooks and repeat the copy+push to update the numbers. Everything shown is
metrics only; the underlying tools are source-available (LSAL) and the datasets are public
(see the main repo's `docs/`).
