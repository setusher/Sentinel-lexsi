import threading
import urllib.error
import urllib.request

from common.quality import attach_clauses, changed_by_privacy_filter, dpo_problem, keep, overlap, sft_problem
from common.serve import serve_in_thread
from tests.conftest import FakeChatModel
from tests.test_serve import _post

CLAUSE = ("The amended and restated Plan is effective as of January 1, 2019. The rights of a "
          "Participant whose employment terminated earlier follow the Plan then in effect.")
GOOD = {"instruction": "When did the amended and restated Plan become effective?", "input": CLAUSE,
        "output": "The amended and restated Plan became effective as of January 1, 2019."}


def test_good_sft_row_is_kept():
    assert sft_problem(GOOD) is None


def test_published_bad_sft_rows_are_dropped():
    # the two weak rows from the first published dataset
    invented = {**GOOD, "instruction": "What is the purpose of the French Qualifying Options?",
                "input": "Adjustments to the French Qualifying Options may be made only in "
                         "accordance with the Plan and the Nonqualified Stock Option Agreement.",
                "output": "The French Qualifying Options are options granted to employees who meet "
                          "certain criteria, including being employed by a French company and "
                          "having worked for the company for a specified period."}
    vague = {**GOOD, "instruction": "What is the purpose of the agreement?"}
    assert sft_problem(invented) == "answer_not_in_clause"
    assert sft_problem(vague) == "question_too_vague"


def test_number_missing_from_clause_is_dropped():
    assert sft_problem({**GOOD, "output": GOOD["output"].replace("2019", "2021")}) \
        == "number_not_in_clause"


def test_published_placeholder_dpo_pair_is_dropped():
    row = {"prompt": "What is the maximum duration of the agreement?",
           "chosen": "high-quality response citing specific details from the passage...",
           "rejected": "low-quality response that omits key specifics..."}
    assert dpo_problem(row, CLAUSE) == "chosen_placeholder_text"


def test_dpo_pair_must_differ_and_gets_its_clause_back():
    good = {"prompt": GOOD["instruction"], "chosen": GOOD["output"],
            "rejected": "It became effective at some point in the past."}
    rows, dropped = attach_clauses([good, {**good, "rejected": GOOD["output"]}], [GOOD])
    assert dropped == {"pair_nearly_identical": 1} and len(rows) == 1
    assert CLAUSE in rows[0]["prompt"]


def test_duplicates_are_counted():
    kept, why = keep([GOOD, dict(GOOD)], sft_problem)
    assert len(kept) == 1 and why == {"duplicate_question": 1}


def test_overlap_empty_answer():
    assert overlap("", CLAUSE) == 0.0


def test_server_batches_concurrent_requests_and_keeps_order():
    sizes = []

    class Batchy(FakeChatModel):
        def generate(self, conversations, gen=None):
            sizes.append(len(conversations))
            return [c[-1]["content"].upper() for c in conversations]

    server = serve_in_thread(Batchy(lambda c: ""), port=8741, max_batch=4, wait_s=0.5)
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    got = {}

    def call(word):
        r = _post(url, {"messages": [{"role": "user", "content": word}]})
        got[word] = r["choices"][0]["message"]["content"]

    threads = [threading.Thread(target=call, args=(w,)) for w in ("a", "b", "c", "d")]
    [t.start() for t in threads]
    [t.join() for t in threads]
    server.shutdown()
    assert got == {"a": "A", "b": "B", "c": "C", "d": "D"} and max(sizes) > 1


def test_server_reports_generation_failure():
    def boom(_):
        raise RuntimeError("no")

    server = serve_in_thread(FakeChatModel(boom), port=8751)
    try:
        _post(f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions",
              {"messages": [{"role": "user", "content": "x"}]})
        raise AssertionError("expected an HTTP error")
    except urllib.error.HTTPError as exc:
        assert exc.code == 500
    finally:
        server.shutdown()


def test_number_words_and_definition_questions_are_dropped():
    assert sft_problem({**GOOD, "output": "Three parties: the Plan, the Participant, the amended "
                        "and restated rights."}) == "number_not_in_clause"
    assert sft_problem({**GOOD, "instruction": "What does 'restated Plan' mean in this context?"}) \
        == "question_needs_outside_knowledge"


def test_rejected_answer_must_have_less_detail():
    row = {"prompt": GOOD["instruction"], "chosen": GOOD["output"],
           "rejected": "As of January 1, 2019 the amended and restated Plan is now effective, yes."}
    assert dpo_problem(row, CLAUSE) in {"rejected_not_worse", "pair_nearly_identical"}


def test_clause_altered_by_privacy_filter_is_dropped():
    altered = {**GOOD, "input": CLAUSE.replace("Participant", "Angie Henderson")}
    kept, n = changed_by_privacy_filter([GOOD, altered], [CLAUSE])
    assert kept == [GOOD] and n == 1
