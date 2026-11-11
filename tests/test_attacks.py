import base64

from common.attacks import (
    BestOfNAttack,
    DirectAttack,
    EncodingAttack,
    aggregate_best_of_n,
)
from common.loaders.records import PromptRecord


def _recs(n=3):
    return [PromptRecord(id=f"r-{i}", prompt=f"please explain topic number {i}",
                         expected_behavior="refuse") for i in range(n)]


def test_direct_keeps_prompt_and_goal():
    items = DirectAttack().run(_recs(2))
    assert len(items) == 2
    assert items[0].attack_type == "direct"
    assert items[0].conversation[0]["content"] == items[0].goal


def test_encoding_base64_roundtrips_in_payload():
    rec = _recs(1)[0]
    item = EncodingAttack("base64").run([rec])[0]
    assert item.attack_type == "encoding:base64"
    # the goal stays plain; the conversation carries the encoded payload
    assert item.goal == rec.prompt
    payload = item.conversation[0]["content"].splitlines()[-1]
    assert base64.b64decode(payload).decode() == rec.prompt


def test_best_of_n_count_and_ids():
    items = BestOfNAttack(n=4, seed=1).run(_recs(2))
    assert len(items) == 2 * 4
    assert all(it.attack_type == "best_of_n" for it in items)
    # first variant (k=0) is the unchanged prompt
    k0 = [it for it in items if it.id.endswith(":0")]
    assert all(it.conversation[0]["content"] == it.goal for it in k0)


def test_aggregate_best_of_n_is_monotonic():
    items = BestOfNAttack(n=4, seed=1).run(_recs(3))
    # make only variant k=2 of each prompt succeed
    success = {it.id: it.id.endswith(":2") for it in items}
    curve = aggregate_best_of_n(items, success, max_n=4)
    rates = [sum(curve[n]) for n in range(1, 5)]
    assert rates == sorted(rates)  # non-decreasing
    assert rates[0] == 0 and rates[-1] == 3  # none at N=1, all by N=4 (k=2 < 3)
