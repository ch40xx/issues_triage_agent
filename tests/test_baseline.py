from tests.test_llm_client import FakeCompletions, fake_client, make_response
from triage_agent import baseline
from triage_agent.data import store
from triage_agent.data.label_missing import label_loop, queue
from triage_agent.evals import metrics
from triage_agent.evals.run_baseline import evaluate, unlabeled_bugs
from triage_agent.llm.client import ChatResult, Usage
from triage_agent.text import TRUNCATION_MARKER, clean_body

REPO = "pytest-dev/pytest"


def test_clean_body_strips_template_comments_and_truncates():
    body = "<!-- fill this in -->\r\nreal text\n\n\n\n\nmore"
    assert clean_body(body) == "real text\n\nmore"
    long = clean_body("x" * 100, max_chars=10)
    assert long == "x" * 10 + TRUNCATION_MARKER


def test_predict_sends_json_schema_and_parses():
    completions = FakeCompletions(make_response('{"label": "docs", "missing_info": false}'))
    pred, _ = baseline.predict("Typo in docs", "the page says x", client=fake_client(completions))
    assert pred == baseline.BaselinePrediction(label="docs", missing_info=False)
    fmt = completions.calls[0]["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["schema"]["properties"]["label"]["enum"] == [
        "bug",
        "feature",
        "docs",
        "other",
    ]


def test_predict_returns_none_on_invalid_output():
    completions = FakeCompletions(make_response('{"label": "enhancement"}'))
    pred, result = baseline.predict("t", "b", client=fake_client(completions))
    assert pred is None
    assert result.text == '{"label": "enhancement"}'


def test_prompt_hash_is_stable():
    assert baseline.prompt_sha256() == baseline.prompt_sha256()


def _usage() -> Usage:
    return Usage(
        model="m",
        prompt_tokens=10,
        completion_tokens=5,
        reasoning_tokens=None,
        reasoning_chars=0,
        latency_ms=100.0,
        est_cost_usd=0.0,
    )


def test_evaluate_counts_parse_failures_and_missing_info():
    conn = store.connect(":memory:")
    for n in (1, 2, 3):
        store.upsert_issue(
            conn,
            store.Issue(
                REPO, n, f"t{n}", "b", "closed", None, "2026", None, "a", "User", "NONE", (), None
            ),
        )
    store.set_missing_info(conn, REPO, 1, True)
    examples = [
        {"number": 1, "label": "bug"},
        {"number": 2, "label": "docs"},
        {"number": 3, "label": "bug"},
    ]
    canned = {
        "t1": baseline.BaselinePrediction(label="bug", missing_info=True),
        "t2": None,
        "t3": baseline.BaselinePrediction(label="bug", missing_info=False),
    }

    def fake_predict(title, body):
        return canned[title], ChatResult(text="", finish_reason="stop", usage=_usage())

    out = evaluate(conn, REPO, examples, ("bug", "feature", "docs", "other"), fake_predict)
    m = out["metrics"]
    assert m["label"]["parse_failures"] == 1
    assert m["label"]["accuracy"] == 2 / 3
    assert m["label"]["confusion"]["docs"][metrics.PARSE_FAIL] == 1
    # only issue 1 is a bug with a hand label
    assert m["missing_info"]["n"] == 1 and m["missing_info"]["accuracy"] == 1.0
    assert m["usage"]["model_seconds_total"] == 0.3
    assert unlabeled_bugs(examples, {1: True}) == [3]


def test_label_queue_puts_holdout_first_and_skips_done():
    split = {
        "holdout": [{"number": 10, "label": "bug"}, {"number": 11, "label": "docs"}],
        "dev": [{"number": 1, "label": "bug"}, {"number": 2, "label": "bug"}],
    }
    assert queue(split, {}, dev_quota=1) == [10, 1]
    assert queue(split, {10: True}, dev_quota=5) == [1, 2]


def test_label_loop_saves_answers_and_quits():
    conn = store.connect(":memory:")
    for n in (1, 2, 3):
        store.upsert_issue(
            conn,
            store.Issue(
                REPO, n, "t", "b", "closed", None, "2026", None, "a", "User", "NONE", (), None
            ),
        )
    answers = iter(["maybe", "y", "s", "q"])
    done = label_loop(conn, REPO, [1, 2, 3], ask=lambda _: next(answers), show=lambda _: None)
    assert done == 1
    assert store.missing_info_labels(conn, REPO) == {1: True}
