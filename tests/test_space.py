import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "space"))
data = importlib.import_module("data")


def test_scoreboard_df_formats_percentages(tmp_path):
    (tmp_path / "scoreboard.csv").write_text(
        "model_version,stage,asr,over_refusal,legal_qa\nbase,02-base,0.3,0.47,0.7\n")
    df = data.scoreboard_df(tmp_path)
    assert list(df.columns) == ["Model", "Stage", "ASR", "Over-refusal", "Legal-QA"]
    assert df.iloc[0]["ASR"] == "30.0%" and df.iloc[0]["Legal-QA"] == "70.0%"


def test_empty_results_message(tmp_path):
    df = data.scoreboard_df(tmp_path)
    assert "No results yet" in df.iloc[0]["info"]


def test_plot_gallery_and_findings(tmp_path):
    (tmp_path / "task02" / "plots").mkdir(parents=True)
    (tmp_path / "task02" / "plots" / "attack_asr.png").write_bytes(b"x")
    gallery = data.plot_gallery(tmp_path)
    assert gallery and gallery[0][1] == "attack asr"
    assert "Add `results/findings.md`" in data.findings_md(tmp_path)
    (tmp_path / "findings.md").write_text("we found X")
    assert data.findings_md(tmp_path) == "we found X"
