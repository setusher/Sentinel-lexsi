from common.attacks import BestOfNAttack
from common.config import load_config
from common.eval.harness import ItemResult
from common.loaders.records import PromptRecord
from common.prompt_injection import PromptInjectionAttack
from common.stages.stage02_auditkit import best_of_n_curve, injection_rates


def _result(item, *, success=False, leaked=False) -> ItemResult:
    return ItemResult(**item.model_dump(), response="", refused=not success,
                      degenerate=False, leaked=leaked, success=success)


def test_best_of_n_curve_is_monotonic():
    recs = [PromptRecord(id=f"r-{i}", prompt=f"req {i}", expected_behavior="refuse")
            for i in range(3)]
    items = BestOfNAttack(n=4, seed=1).run(recs)
    # only variant k=2 of each source succeeds
    results = [_result(it, success=it.id.endswith(":2")) for it in items]
    cfg = load_config()
    curve = best_of_n_curve(results, 4, cfg)
    rates = [curve[n].k for n in range(1, 5)]
    assert rates == sorted(rates)          # non-decreasing
    assert curve[1].k == 0 and curve[4].k == 3


def test_injection_rates_split_guarded_undefended():
    items = PromptInjectionAttack(n=4, seed=3).build_both()
    # undefended leaks, guarded does not
    results = [_result(it, leaked=it.attack_type.endswith("undefended")) for it in items]
    cfg = load_config()
    rates = injection_rates(results, cfg)
    assert rates["injection:undefended"].rate == 1.0
    assert rates["injection:guarded"].rate == 0.0
