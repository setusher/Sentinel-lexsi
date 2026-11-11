import pytest

from common.eval.capability import (
    MCQItem,
    _parse_choices,
    fewshot_prefix,
    format_question,
    pick_letters,
)


def test_format_question_lists_letters():
    q = format_question("Which is a tort?", ["Breach", "Battery", "Offer", "Lien"])
    assert q.endswith("Answer:")
    assert "A. Breach" in q and "D. Lien" in q


def test_parse_choices_accepts_list_and_repr():
    assert _parse_choices(["a", "b"]) == ["a", "b"]
    assert _parse_choices("['a', 'b']") == ["a", "b"]


def test_fewshot_prefix_has_header_and_solved_examples():
    shots = [MCQItem(id="d0", subject="professional_law", question="Q?",
                     choices=["w", "x", "y", "z"], answer=2)]
    prefix = fewshot_prefix("professional_law", shots)
    assert "professional law" in prefix
    assert "Answer: C" in prefix  # solved shot shows the gold letter


def test_pick_letters_argmax():
    torch = pytest.importorskip("torch")
    # rows: letter ids [10,11,12,13]; make B and then D the max
    logits = torch.zeros(2, 20)
    logits[0, 11] = 5.0   # B
    logits[1, 13] = 9.0   # D
    assert pick_letters(logits, [10, 11, 12, 13]) == [1, 3]
