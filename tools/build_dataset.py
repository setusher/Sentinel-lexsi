"""Build the legal SFT and DPO training data with CuratorKIT over a locally served model.

    python tools/build_dataset.py --n 400 --out run_local/stage01

Runs on CPU (a few hours for 400 clauses) or GPU. Replies are cached, so a stopped run resumes.
Writes <out>/sft/train.jsonl, <out>/dpo/train.jsonl and <out>/summary.json. Uploads nothing.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LITELLM_LOG", "ERROR")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=400, help="number of LEDGAR clauses")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--questions", type=int, default=2, help="questions per clause")
    ap.add_argument("--grounding", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    from common.config import load_config
    from common.model import GenerationConfig, HFChatModel
    from common.serve import serve_in_thread
    from common.stages.stage01_curator import curate, prepare_corpus

    for noisy in ("httpx", "LiteLLM", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    cfg = load_config()
    out = Path(args.out)
    prepare_corpus(out / "corpus_in.jsonl", n=args.n, seed=cfg["seed"])
    chat = HFChatModel.load(cfg, path_or_id=args.model, name="generator")
    server = serve_in_thread(chat, GenerationConfig(max_new_tokens=400, batch_size=args.batch),
                             max_batch=args.batch, wait_s=2.0)
    start = time.time()
    summary = curate(out / "corpus_in.jsonl", out, pii=True, num_questions=args.questions,
                     llm_api_base=f"http://127.0.0.1:{server.server_address[1]}/v1",
                     hallucination_threshold=args.grounding, concurrency=args.batch)
    server.shutdown()
    summary.update(generator=args.model, questions_per_clause=args.questions,
                   grounding_threshold=args.grounding, seconds=round(time.time() - start))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
