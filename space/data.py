"""Data loading for the Space (no gradio) — reads committed metrics only."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = next((p for p in (HERE / "results", HERE.parent / "results") if p.exists()),
                       HERE / "results")

_DISPLAY_COLS = {"model_version": "Model", "stage": "Stage", "asr": "ASR",
                 "over_refusal": "Over-refusal", "legal_qa": "Legal-QA"}
_PCT_COLS = {"asr", "over_refusal", "legal_qa"}


def _pct(v: object) -> str:
    try:
        return f"{100 * float(v):.1f}%"
    except (TypeError, ValueError):
        return "—"


def scoreboard_df(results: Path | None = None) -> pd.DataFrame:
    results = results or DEFAULT_RESULTS
    path = results / "scoreboard.csv"
    if not path.exists():
        return pd.DataFrame({"info": ["No results yet — run the notebooks and push results/."]})
    df = pd.read_csv(path)
    out = pd.DataFrame()
    for col, label in _DISPLAY_COLS.items():
        if col in df.columns:
            out[label] = df[col].map(_pct) if col in _PCT_COLS else df[col]
    return out


def scoreboard_md(results: Path | None = None) -> str:
    path = (results or DEFAULT_RESULTS) / "scoreboard.md"
    return path.read_text() if path.exists() else "_No scoreboard yet._"


def findings_md(results: Path | None = None) -> str:
    path = (results or DEFAULT_RESULTS) / "findings.md"
    if path.exists():
        return path.read_text()
    return "_Add `results/findings.md` (a short 'what we found') and it shows here._"


def plot_gallery(results: Path | None = None) -> list[tuple[str, str]]:
    results = results or DEFAULT_RESULTS
    return [(str(png), png.stem.replace("_", " ")) for png in sorted(results.glob("**/*.png"))]
