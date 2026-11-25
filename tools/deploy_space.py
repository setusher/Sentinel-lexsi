"""Upload the static results viewer + write-up + metrics to a Hugging Face Space.

Allow-list only: the page, the write-up and committed metric files. Raw generations
(``raw/``) and anything else are never uploaded. Old ``results/`` on the Space are
deleted in the same commit, so no stale file survives.

    python tools/deploy_space.py --space <user>/Sentinel-lexsi --dry-run   # list what would go up
    python tools/deploy_space.py --space <user>/Sentinel-lexsi             # upload

Needs a Hugging Face **write** token: ``HF_TOKEN`` env var, or ``hf auth login`` once.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOW = [
    ("space_static/index.html", "index.html"),
    ("space_static/README.md", "README.md"),
    ("WRITEUP.md", "WRITEUP.md"),
]
RESULT_GLOBS = ["scoreboard.csv", "scoreboard.md", "findings.md", "plots/*.png",
                "task*/scorecards/*.json", "task*/labels/*.jsonl", "task*/breakdown/*.json"]


def bundle(dest: Path) -> list[str]:
    files = []
    for src, dst in ALLOW:
        (dest / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / src, dest / dst)
        files.append(dst)
    for pattern in RESULT_GLOBS:
        for f in sorted((ROOT / "results").glob(pattern)):
            if "raw" in f.parts:
                continue  # never upload raw generations
            rel = Path("results") / f.relative_to(ROOT / "results")
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dest / rel)
            files.append(str(rel))
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--space", required=True, help="Space id, e.g. yourname/Sentinel-lexsi")
    ap.add_argument("--dry-run", action="store_true", help="list the files, upload nothing")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        files = bundle(Path(tmp))
        print(f"{len(files)} files to upload to spaces/{args.space}:")
        for f in files:
            print("  ", f)
        assert not any("raw" in Path(f).parts for f in files), "raw/ must never be uploaded"
        if args.dry_run:
            print("dry run: nothing uploaded")
            return
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.upload_folder(folder_path=tmp, repo_id=args.space, repo_type="space",
                          delete_patterns=["results/**"],
                          commit_message="Update results viewer, write-up and metrics")
        print(f"done: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
