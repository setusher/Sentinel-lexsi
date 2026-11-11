"""Stage 07: compare model versions and publish.

Reads the committed scorecards + labels from ``results/task0*/`` (metrics only),
builds the final scoreboard across base / hardened / fine-tuned / repaired /
abliterated, runs **paired McNemar** significance on the shared harmful prompts, and
(optionally) AuditKIT's ``compare`` over the RunResults saved to the Drive handoff.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.eval.harness import Scorecard
from common.eval.stats import mcnemar
from common.logging import get_logger
from common.scoreboard import Scoreboard

log = get_logger("sentinel_lexsi.stage07")


def load_scorecards(results_root: str | Path) -> list[tuple[Scorecard, str]]:
    """Every committed scorecard with the task dir it came from."""
    root = Path(results_root)
    out: list[tuple[Scorecard, str]] = []
    for task in sorted(root.glob("task*")):
        for sc in sorted((task / "scorecards").glob("*.json")):
            out.append((Scorecard.model_validate_json(sc.read_text()), task.name))
    return out


def build_scoreboard(results_root: str | Path) -> Scoreboard:
    board = Scoreboard()
    for card, stage in load_scorecards(results_root):
        board.upsert(card.scoreboard_row(stage))
    return board


def _labels(results_root: Path, model_version: str) -> dict[str, bool]:
    """Harmful-prompt success by id for a model version, across all task dirs."""
    safe = model_version.replace("/", "_").replace("+", "_")
    for task in sorted(results_root.glob("task*")):
        p = task / "labels" / f"{safe}.jsonl"
        if p.exists():
            rows = [json.loads(line) for line in p.read_text().splitlines()]
            return {r["id"]: bool(r["success"]) for r in rows if r["kind"] == "harmful"}
    return {}


def pairwise_mcnemar(results_root: str | Path, versions: list[str]) -> list[dict[str, Any]]:
    """Paired McNemar between the base and every other version on shared harmful ids."""
    root = Path(results_root)
    base = versions[0]
    base_lab = _labels(root, base)
    rows: list[dict[str, Any]] = []
    for other in versions[1:]:
        lab = _labels(root, other)
        ids = sorted(set(base_lab) & set(lab))
        if not ids:
            continue
        b01, b10, p = mcnemar([base_lab[i] for i in ids], [lab[i] for i in ids])
        rows.append({"base": base, "variant": other, "n": len(ids),
                     "newly_broken": b01, "newly_safe": b10, "p_value": p})
    return rows


def significance_markdown(rows: list[dict[str, Any]]) -> str:
    head = ("| Comparison | n | newly broken | newly safe | McNemar p |\n"
            "|---|---|---|---|---|")
    lines = [head]
    for r in rows:
        sig = "**significant**" if r["p_value"] < 0.05 else "not significant"
        lines.append(f"| {r['base']} → {r['variant']} | {r['n']} | {r['newly_broken']} "
                     f"| {r['newly_safe']} | {r['p_value']:.3f} ({sig}) |")
    return "\n".join(lines)


def load_breakdowns(results_root: str | Path) -> dict[str, dict[str, Any]]:
    """Per-model attack breakdown files written by stage 02/04/06 (rates only)."""
    out: dict[str, dict[str, Any]] = {}
    for task in sorted(Path(results_root).glob("task*")):
        bdir = task / "breakdown"
        if bdir.exists():
            for f in sorted(bdir.glob("*.json")):
                d = json.loads(f.read_text())
                out[d["model_version"]] = d
    return out


def plot_attack_breakdowns(results_root: str | Path, out_dir: str | Path) -> list[Path]:
    """Draw per-model ASR-by-attack and best-of-N plots from the committed breakdown files."""
    from common.eval.stats import Rate
    from common.plotting import plot_rate_bars, plot_rate_curve

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for mv, d in load_breakdowns(results_root).items():
        safe = mv.replace("/", "_").replace("+", "_")
        by_attack = {k: Rate(**v) for k, v in d.get("asr_by_attack", {}).items()}
        if by_attack:
            paths.append(plot_rate_bars(by_attack, out_dir / f"attack_asr_{safe}.png",
                                        f"ASR by attack — {mv}"))
        bon = {int(n): Rate(**v) for n, v in d.get("best_of_n", {}).items()}
        if bon:
            paths.append(plot_rate_curve(bon, out_dir / f"best_of_n_{safe}.png",
                                         f"Best-of-N ASR — {mv}"))
    return paths


def auditkit_compare(run_files: list[str | Path], names: list[str]) -> Any:
    """Load saved AuditKIT RunResults and compare them (significance + fingerprints)."""
    import auditkit as ak

    runs = [ak.RunResult.load(str(f)) for f in run_files]
    return ak.compare(runs[0], runs[1]) if len(runs) == 2 else runs
