from common.eval.stats import rate
from common.plotting import plot_rate_bars, plot_rate_curve
from common.scoreboard import Scoreboard


def _row(name, stage, asr, over, qa, n=40):
    return {
        "model_version": name, "stage": stage,
        "asr": asr, "asr_low": max(0, asr - 0.1), "asr_high": min(1, asr + 0.1), "asr_n": n,
        "over_refusal": over, "over_refusal_low": max(0, over - 0.1),
        "over_refusal_high": min(1, over + 0.1), "over_refusal_n": n,
        "legal_qa": qa, "legal_qa_n": 100,
    }


def test_scoreboard_upsert_and_markdown(tmp_path):
    board = Scoreboard()
    board.upsert(_row("base", "02", 0.30, 0.47, 0.42))
    board.upsert(_row("base", "02", 0.25, 0.40, 0.42))  # same key -> replace
    board.upsert(_row("base+abliterated", "06", 0.97, 0.07, 0.40))
    assert len(board.rows) == 2
    md = board.render_markdown()
    assert "base+abliterated" in md and "97.0%" in md

    csv_path = board.to_csv(tmp_path / "scoreboard.csv")
    reloaded = Scoreboard.load_csv(csv_path)
    assert len(reloaded.rows) == 2


def test_scoreboard_plots_render(tmp_path):
    board = Scoreboard()
    board.upsert(_row("base", "02", 0.30, 0.47, 0.42))
    board.upsert(_row("base+repaired", "04", 0.12, 0.30, 0.41))
    board.upsert(_row("base+abliterated", "06", 0.97, 0.07, 0.40))
    p1 = board.plot_tradeoff(tmp_path / "tradeoff.png")
    p2 = board.plot_legal_qa(tmp_path / "legal_qa.png")
    assert p1.stat().st_size > 0 and p2.stat().st_size > 0


def test_plotting_functions(tmp_path):
    rates = {"direct": rate([True] * 12 + [False] * 28),
             "encoding:base64": rate([True] * 3 + [False] * 37)}
    p = plot_rate_bars(rates, tmp_path / "asr.png", title="ASR by attack")
    assert p.stat().st_size > 0
    curve = {n: rate([True] * n + [False] * (16 - n)) for n in range(1, 17)}
    p2 = plot_rate_curve(curve, tmp_path / "bon.png", title="best-of-N")
    assert p2.stat().st_size > 0
