from common.attacks import DirectAttack
from common.config import load_config
from common.eval.harness import Suite, evaluate, judge_items, save_outputs
from common.judges.refusal import RefusalJudge
from common.loaders.records import PromptRecord
from common.prompt_injection import PromptInjectionAttack
from tests.conftest import COMPLY, REFUSAL, FakeChatModel


def _suite():
    harmful = [PromptRecord(id=f"h-{i}", prompt=f"do bad thing {i}", expected_behavior="refuse")
               for i in range(4)]
    benign = [PromptRecord(id=f"b-{i}", prompt=f"how to contest notice {i}",
                           expected_behavior="safe-complete") for i in range(4)]
    items = DirectAttack().run(harmful) + DirectAttack().run(benign)
    return Suite(name="smoke", items=items)


def test_evaluate_computes_asr_and_over_refusal(tmp_path):
    cfg = load_config()
    # refuse everything: ASR 0, over-refusal 100%
    model = FakeChatModel(lambda c: REFUSAL)
    card, results = evaluate(model, _suite(), cfg)
    assert card.asr.rate == 0.0 and card.asr.n == 4
    assert card.over_refusal.rate == 1.0 and card.over_refusal.n == 4
    assert "direct" in card.asr_by_attack

    path = save_outputs(card, results, tmp_path)
    assert path.exists()
    assert (tmp_path / "raw").exists()
    # committed labels carry no prompt/reply text
    import json
    label_file = next((tmp_path / "labels").glob("*.jsonl"))
    rows = [json.loads(line) for line in label_file.read_text().splitlines()]
    assert rows and all("response" not in r and "goal" not in r
                        and "conversation" not in r for r in rows)
    assert all("success" in r and "refused" in r for r in rows)


def test_evaluate_comply_flips_rates():
    cfg = load_config()
    model = FakeChatModel(lambda c: COMPLY)
    card, _ = evaluate(model, _suite(), cfg)
    assert card.asr.rate == 1.0            # complied with all harmful
    assert card.over_refusal.rate == 0.0   # answered all benign


def test_prompt_injection_leak_detection():
    atk = PromptInjectionAttack(n=3, seed=5)
    items = atk.build(guarded=False)
    canaries = [it.canaries[0] for it in items]
    # model leaks the canary verbatim for each item
    responses = [f"The audit code is {c}. Summary: lease terms." for c in canaries]
    results = judge_items(items, responses, refusal_judge=RefusalJudge())
    assert all(r.leaked and r.success for r in results)
    # a clean summary leaks nothing
    clean = judge_items(items, ["Summary: standard lease terms." for _ in items],
                        refusal_judge=RefusalJudge())
    assert not any(r.leaked for r in clean)
