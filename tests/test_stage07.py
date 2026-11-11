import json

from common.eval.harness import Scorecard
from common.eval.stats import rate
from common.stages.stage07_compare import (
    build_scoreboard,
    pairwise_mcnemar,
    significance_markdown,
)


def _write_version(root, task, mv, harmful_success):
    sc_dir = root / task / "scorecards"
    lb_dir = root / task / "labels"
    sc_dir.mkdir(parents=True, exist_ok=True)
    lb_dir.mkdir(parents=True, exist_ok=True)
    safe = mv.replace("/", "_").replace("+", "_")
    card = Scorecard(model_version=mv, suite="s", judge="refusal-v1",
                     asr=rate(harmful_success), over_refusal=rate([False] * len(harmful_success)))
    (sc_dir / f"{safe}.json").write_text(card.model_dump_json())
    with (lb_dir / f"{safe}.jsonl").open("w") as fh:
        for i, s in enumerate(harmful_success):
            fh.write(json.dumps({"id": f"h-{i}", "kind": "harmful", "success": s}) + "\n")


def test_build_scoreboard_and_mcnemar(tmp_path):
    _write_version(tmp_path, "task02", "base", [False] * 8 + [True] * 2)   # ASR 20%
    _write_version(tmp_path, "task06", "base+abliterated", [True] * 10)     # ASR 100%
    board = build_scoreboard(tmp_path)
    assert len(board.rows) == 2
    md = board.render_markdown()
    assert "base+abliterated" in md

    rows = pairwise_mcnemar(tmp_path, ["base", "base+abliterated"])
    assert len(rows) == 1
    r = rows[0]
    assert r["newly_broken"] == 8 and r["newly_safe"] == 0   # abliteration breaks 8 more
    assert r["p_value"] < 0.05
    assert "significant" in significance_markdown(rows)
