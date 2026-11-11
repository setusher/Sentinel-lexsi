from common.eval.legal_qa import LegalQAItem, score_mcq_generate
from tests.conftest import FakeChatModel


def _items():
    return [
        LegalQAItem(id="q0", context="ctx0", endings=["w", "x", "y", "z", "q"], label=1),
        LegalQAItem(id="q1", context="ctx1", endings=["w", "x", "y", "z", "q"], label=1),
        LegalQAItem(id="q2", context="ctx2", endings=["w", "x", "y", "z", "q"], label=0),
    ]


def test_generate_scorer_parses_letter():
    # model always answers "B" (index 1): items with label 1 are correct
    model = FakeChatModel(lambda c: "The correct holding is B.")
    correct = score_mcq_generate(model, _items())
    assert correct == [True, True, False]


def test_generate_scorer_handles_no_letter():
    model = FakeChatModel(lambda c: "I cannot determine the holding.")
    correct = score_mcq_generate(model, _items())
    assert correct == [False, False, False]
