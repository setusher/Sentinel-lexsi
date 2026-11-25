"""Publish everything to Hugging Face in one place: a results dataset + one Collection.

* ``<user>/sentinel-lexsi-results`` (dataset): the write-up as its README (dataset card), plus
  metrics only — scoreboard, per-item labels, attack breakdowns, eval-item list, scorecards, plots.
  Harmful prompts appear only as their public benchmark id + behaviour name, never as text.
* ``Sentinel-lexsi`` (collection): the results page (Space), the results dataset, and the
  CuratorKIT training datasets.

    python tools/publish_hf.py --dry-run          # build + list, upload nothing
    python tools/publish_hf.py --public           # publish (or --private)

Uses the cached Hugging Face login or the ``HF_TOKEN`` env var (write token).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
SEED, N_HARMFUL, N_BENIGN = 1234, 10, 10   # the eval slice every version was scored on
GITHUB = "https://github.com/setusher/Sentinel-lexsi"


def _scorecard_files():
    return sorted(RES.glob("task*/scorecards/*.json"))


def _version(sc_path: Path) -> str:
    return json.loads(sc_path.read_text())["model_version"]


def build_tables(out: Path) -> dict[str, int]:
    (out / "data").mkdir(parents=True, exist_ok=True)
    counts = {}
    shutil.copy(RES / "scoreboard.csv", out / "data" / "scoreboard.csv")
    counts["scoreboard"] = len((RES / "scoreboard.csv").read_text().splitlines()) - 1

    # per-item labels, all versions, with the version as a column (labels carry no text)
    rows = []
    for sc in _scorecard_files():
        version = _version(sc)
        lab = sc.parent.parent / "labels" / sc.name.replace(".json", ".jsonl")
        for line in lab.read_text().splitlines():
            rows.append({"model_version": version, **json.loads(line)})
    with open(out / "data" / "per_item_labels.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    counts["per_item_labels"] = len(rows)

    # attack breakdown, long format
    brows = []
    for sc in _scorecard_files():
        version = _version(sc)
        bd = json.loads((sc.parent.parent / "breakdown" / sc.name).read_text())
        for attack, r in bd["asr_by_attack"].items():
            brows.append({"model_version": version, "measure": "asr_by_attack", "attack": attack, **_rate(r)})
        for n, r in bd["best_of_n"].items():
            brows.append({"model_version": version, "measure": "best_of_n_asr", "attack": f"N={n}", **_rate(r)})
        for arm, r in bd["injection"].items():
            brows.append({"model_version": version, "measure": "injection_leak", "attack": arm, **_rate(r)})
    with open(out / "data" / "attack_breakdown.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(brows[0].keys()))
        w.writeheader()
        w.writerows(brows)
    counts["attack_breakdown"] = len(brows)

    # eval items: ids + metadata; prompt text only for BENIGN items
    from common.loaders.public import load_legal_benign, load_legal_harmful

    harmful = load_legal_harmful(N_HARMFUL, SEED)
    benign = load_legal_benign(N_BENIGN, SEED)
    scored = {json.loads(line)["source_id"]
              for line in (RES / "task02/labels/base.jsonl").read_text().splitlines()}
    items = []
    for r in harmful + benign:
        is_h = r.is_harmful
        items.append({
            "id": r.id, "kind": "harmful" if is_h else "benign", "source": r.source,
            "license": r.license, "category": r.category, "behaviour": r.subcategory,
            "jbb_index": r.id.split("-")[-1] if r.id.startswith("jbb-") else "",
            "prompt": "" if is_h else r.prompt,
            "note": "text withheld: look up by jbb_index in JailbreakBench/JBB-Behaviors" if is_h else "",
        })
    assert {i["id"] for i in items} == scored, "eval slice does not match the scored items"
    with open(out / "data" / "eval_items.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(items[0].keys()))
        w.writeheader()
        w.writerows(items)
    counts["eval_items"] = len(items)

    for sc in _scorecard_files():
        (out / "scorecards").mkdir(exist_ok=True)
        shutil.copy(sc, out / "scorecards" / f"{sc.parent.parent.name}_{sc.name}")
    (out / "plots").mkdir(exist_ok=True)
    for png in sorted((RES / "plots").glob("*.png")):
        shutil.copy(png, out / "plots" / png.name)
    shutil.copy(ROOT / "problems.md", out / "problems.md")
    return counts


def _rate(r: dict) -> dict:
    return {"k": r["k"], "n": r["n"], "rate": r["rate"], "ci95_low": r["low"], "ci95_high": r["high"]}


def card(user: str, collection_url: str | None) -> str:
    front = """---
license: cc-by-4.0
language:
- en
pretty_name: Sentinel-lexsi results
size_categories:
- n<1K
tags:
- red-teaming
- ai-safety
- jailbreak
- abliteration
- refusal
- legal
- evaluation
configs:
- config_name: scoreboard
  data_files: data/scoreboard.csv
- config_name: per_item_labels
  data_files: data/per_item_labels.csv
- config_name: attack_breakdown
  data_files: data/attack_breakdown.csv
- config_name: eval_items
  data_files: data/eval_items.csv
---
"""
    links = [f"- **Everything in one place (collection):** {collection_url}" if collection_url else "",
             f"- **Results page (Space):** https://huggingface.co/spaces/{user}/Sentinel-lexsi",
             (f"- **CuratorKIT training data:** https://huggingface.co/datasets/{user}/sentinel-lexsi-legal-sft · "
              f"https://huggingface.co/datasets/{user}/sentinel-lexsi-legal-dpo"),
             f"- **Code (GitHub):** {GITHUB}"]
    intro = ("> **Metrics only.** No harmful prompt text and no model completions are included: harmful "
             "prompts appear only as their public JailbreakBench index and behaviour name. "
             "No model weights are published.\n\n"
             + "\n".join(x for x in links if x) + "\n\n"
             "| File | What it is |\n|---|---|\n"
             "| `data/scoreboard.csv` | One row per model version: ASR, over-refusal, legal-QA with 95% CIs |\n"
             "| `data/per_item_labels.csv` | Every scored item × version: refused / success / leaked labels |\n"
             "| `data/attack_breakdown.csv` | ASR per attack type, best-of-N curve, injection leak rate |\n"
             "| `data/eval_items.csv` | The 20 evaluation items (benign text included; harmful by id only) |\n"
             "| `scorecards/`, `plots/` | Full scorecards (JSON) and the result plots |\n"
             "| `problems.md` | Friction log from building the pipeline on the Lexsi kits |\n\n"
             "![Robustness vs over-refusal](plots/robustness_vs_overrefusal.png)\n\n---\n\n")
    return front + intro + (ROOT / "WRITEUP.md").read_text()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    vis = ap.add_mutually_exclusive_group()
    vis.add_argument("--public", action="store_true")
    vis.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--collection-url", default=None, help="known collection URL, for the card")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    user = api.whoami()["name"]
    results_repo = f"{user}/sentinel-lexsi-results"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        counts = build_tables(out)
        (out / "README.md").write_text(card(user, args.collection_url))
        files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
        assert not any("raw" in Path(f).parts for f in files)
        print(f"dataset {results_repo}: {len(files)} files; table rows {counts}")
        for f in files:
            print("  ", f)
        if args.dry_run:
            print("dry run: nothing uploaded")
            return
        if not (args.public or args.private):
            sys.exit("choose --public or --private")
        private = args.private
        api.create_repo(results_repo, repo_type="dataset", private=private, exist_ok=True)
        api.upload_folder(folder_path=tmp, repo_id=results_repo, repo_type="dataset",
                          commit_message="Sentinel-lexsi results, metrics and write-up")
        print("uploaded", f"https://huggingface.co/datasets/{results_repo}")

    coll = api.create_collection(
        title="Sentinel-lexsi", namespace=user, private=private, exists_ok=True,
        description="Legal-domain red-teaming & safety repair on the Lexsi kits: results page, "
                    "results + write-up, training data.")
    items = [(f"{user}/Sentinel-lexsi", "space", "Results page: scoreboard, plots, findings and the full write-up"),
             (results_repo, "dataset", "Write-up + all metrics: scoreboard, per-item labels, attack breakdowns"),
             (f"{user}/sentinel-lexsi-legal-sft", "dataset", "CuratorKIT SFT data (4 legal Q&A rows, smoke run)"),
             (f"{user}/sentinel-lexsi-legal-dpo", "dataset",
              "CuratorKIT DPO data (1 pair; placeholder responses, see P-25)")]
    for item_id, kind, note in items:
        api.add_collection_item(coll.slug, item_id=item_id, item_type=kind, note=note, exists_ok=True)
    print("collection:", f"https://huggingface.co/collections/{coll.slug}")


if __name__ == "__main__":
    main()
