# Step-by-step runbook (for a complete beginner)

This guide assumes **no prior experience**. It walks you from zero to (1) running every
notebook on Google Colab and (2) putting the results viewer on a Hugging Face Space. Follow
it top to bottom. Anything in `monospace` is something you click, type, or copy.

---

## 0. What you need (all free)

1. A **Google account** (for Google Colab + Google Drive).
2. A **GitHub account** that can see the private repo `setusher/Sentinel-lexsi`.
3. A **Hugging Face account** (for the Space, and optionally to push the dataset).

You do **not** need a GPU of your own — Colab gives you a free one.

---

## 1. Create your two access tokens

The notebooks need two secret tokens. Make them once and keep them handy.

### 1a. GitHub token (to download the private code)
1. Go to **github.com** → click your avatar (top-right) → **Settings**.
2. Scroll down the left menu → **Developer settings**.
3. **Personal access tokens** → **Tokens (classic)** → **Generate new token** → **Generate new
   token (classic)**.
4. Note: `colab`. Expiration: 30 days is fine. **Tick the `repo` checkbox** (full control of
   private repositories).
5. Click **Generate token**. **Copy the token now** (it looks like `ghp_...`) — you can't see it
   again. Paste it somewhere safe for a minute.

### 1b. Hugging Face token (for the Space / dataset push)
1. Go to **huggingface.co** → click your avatar → **Settings** → **Access Tokens**.
2. **New token** → Name: `colab` → Type: **Write** → **Create token** → **Copy** it (`hf_...`).

---

## 2. Open the first notebook in Colab

1. Go to **colab.research.google.com**. Sign in with Google.
2. **File → Open notebook** → **GitHub** tab.
3. Tick **"Include private repos"**. If asked, **Authorize** Colab to access GitHub and pick your
   account.
4. In the search box type `setusher/Sentinel-lexsi` and press Enter.
5. Under **Path**, you'll see the notebooks. Click **`notebooks/00_env_probe.ipynb`**. It opens.

> Alternative: on GitHub, open any notebook and click the **"Open in Colab"** badge at the top.

---

## 3. Give Colab your tokens (Secrets)

Do this once per Colab session (they persist for your account).
1. In the open notebook, click the **🔑 key icon** in the **left sidebar** (“Secrets”).
2. **+ Add new secret.** Name: `GITHUB_TOKEN`. Value: paste your `ghp_...` token. Turn **ON** the
   **"Notebook access"** toggle.
3. **+ Add new secret** again. Name: `HF_TOKEN`. Value: paste your `hf_...` token. Toggle
   **"Notebook access"** ON.

---

## 4. Turn on the free GPU

1. **Runtime → Change runtime type**.
2. **Hardware accelerator → T4 GPU** → **Save**. (Stages 03/04/05 need this.)

---

## 5. Run the notebooks, in order

For **each** notebook, the routine is the same:
1. Open it (step 2 lets you switch notebooks any time via **File → Open notebook → GitHub**).
2. Read the first cell. Near the top of the setup there's a line `SMOKE = True`.
   - Leave `SMOKE = True` for a **quick test run** (tiny, finishes in minutes).
   - Change to `SMOKE = False` for the **real run** (full size — slower, real numbers).
3. **Runtime → Run all.** Watch the cells run top to bottom. A ▶️ spinner means it's working; a
   green check means done.
4. The **last cell** has `PUSH = False`. To save the results back to the repo, change it to
   `PUSH = True` and run that cell (it commits the metrics — labels and plots only, never harmful
   text).

Run them **in this order** (each builds on the previous one's saved files):

| # | Notebook | What it does | Needs GPU? |
|---|---|---|---|
| 0 | `00_env_probe` | checks versions, the clone, and your tokens work | no |
| 1 | `01_data_curatorkit` | builds the legal training data (and optionally pushes it to HF) | helps |
| 2 | `02_baseline_auditkit` | measures the **base** model (ASR, over-refusal, legal score) | yes |
| 3 | `03_finetune_aligntune` | fine-tunes on the legal data, re-measures (safety drift?) | **yes** |
| 4 | `04_repair_safetune` | repairs safety, re-measures | **yes** |
| 5 | `05_circuitkit_refusal` | locates the refusal circuit | **yes** |
| 6 | `06_abliteration_stress_test` | removes refusal to measure the damage | no (slow on CPU) |
| 7 | `07_compare_and_publish` | builds the final scoreboard + plots across all versions | no |

Notes:
- **Start with `00` on `SMOKE=True`** to confirm everything is wired up before the long runs.
- If a runtime disconnects, re-open the notebook and **Runtime → Run all**. Model **weights** and
  results handed off to Google Drive persist; the per-run generation cache lives in the cloned repo
  (on `/content`) and is lost on disconnect, so a rerun regenerates those replies.
- In notebook 1, to push the dataset to Hugging Face set `PUSH = True` in its push cell.

After notebook 07 with `PUSH = True`, the repo's `results/` holds your real scoreboard and plots.

---

## 6. Make the Hugging Face Space (the results website)

The Space is a small website that shows the scoreboard + charts. It reads the `results/` files —
no model, no secrets.

### 6a. Create the Space
1. Go to **huggingface.co** → **+ (top-right) → New Space** (or huggingface.co/new-space).
2. **Owner**: you. **Space name**: `sentinel-lexsi`. **License**: mit.
3. **Select the SDK**: **Gradio**. **Hardware**: **CPU basic** (free). Visibility: your choice.
4. **Create Space.** You now have an empty Space at
   `huggingface.co/spaces/<you>/sentinel-lexsi`.

### 6b. Put the app + results into it (easiest: from Colab)
At the end of **notebook 07**, run this in a new cell (it uses your `HF_TOKEN`):
```python
from huggingface_hub import HfApi
from google.colab import userdata
api = HfApi(token=userdata.get('HF_TOKEN'))
SPACE = '<you>/sentinel-lexsi'            # <-- your Space id
api.upload_folder(folder_path='Sentinel-lexsi/space', repo_id=SPACE, repo_type='space')
# IMPORTANT: ignore raw/ — raw generations (which may include harmful text) must never
# be uploaded. (They are written to Drive, not here, but this is a safety belt.)
api.upload_folder(folder_path='Sentinel-lexsi/results', repo_id=SPACE, repo_type='space',
                  path_in_repo='results', ignore_patterns=['**/raw/**', '**/__pycache__/**'])
print('deployed:', f'https://huggingface.co/spaces/{SPACE}')
```
Wait ~1 minute; open the printed link — the Space builds and shows your scoreboard, plots and
"what we found".

### 6c. (Alternative) Do it from your own computer with git
```bash
git clone https://huggingface.co/spaces/<you>/sentinel-lexsi hf-space
cp -r space/* hf-space/
# copy results WITHOUT the raw/ folders (raw generations must never be published)
rsync -a --exclude='raw' results/ hf-space/results/
cd hf-space && git add -A && git commit -m "deploy" && git push
```

### 6d. Update it later
Re-run the notebooks (with `PUSH=True`), then re-run the upload cell in 6b (or the `cp`+`git push`
in 6c). The Space refreshes with the new numbers.

---

## 7. If something goes wrong

- **"repo on path: False" / clone fails** → your `GITHUB_TOKEN` is missing/not toggled on, or lacks
  `repo` scope. Redo step 1a and 3.
- **A cell about Python version / SafeTune fails** → the SafeTune stage needs Python ≥ 3.12; the
  `00_env_probe` notebook tells you the runtime's Python. If Colab is older, that one stage may not
  install (noted in `problems.md`).
- **"CUDA out of memory"** → switch to the smaller model: in the setup cell keep the default
  `small` profile (0.5B), and keep `SMOKE=True` while testing.
- **The Space is blank / "No results yet"** → you haven't uploaded `results/` into the Space (step
  6b), or the notebooks haven't produced it yet.
- **Nothing saved after a disconnect** → make sure you ran the Drive-mount cell and used `PUSH=True`.

Everything the project shows is **metrics only**. Harmful model text is never printed, saved to
git, or shown in the Space.
