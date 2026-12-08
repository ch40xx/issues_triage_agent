import json

import pytest

from tests.test_llm_client import FakeCompletions, fake_client, make_response
from triage_agent import baseline
from triage_agent.data import store
from triage_agent.data.label_missing import audit_sample, import_labels, label_loop, queue
from triage_agent.evals import metrics
from triage_agent.evals.run_eval import (
    Prediction,
    RunIncomplete,
    evaluate,
    holdout_blockers,
    load_rows,
    unlabeled_bugs,
)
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


def _usage(node: str = "baseline") -> dict:
    return {
        "node": node,
        "model": "m",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "latency_ms": 100.0,
        "est_cost_usd": 0.0,
    }


def _issues(conn, numbers):
    for n in numbers:
        store.upsert_issue(
            conn,
            store.Issue(
                REPO, n, f"t{n}", "b", "closed", None, "2026", None, "a", "User", "NONE", (), None
            ),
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
    store.set_missing_info(conn, REPO, 1, False, source="claude-x")
    store.set_missing_info(conn, REPO, 3, True, source="claude-x")
    examples = [
        {"number": 1, "label": "bug"},
        {"number": 2, "label": "docs"},
        {"number": 3, "label": "bug"},
    ]
    canned = {
        "t1": Prediction("bug", True, "auto", [_usage()]),
        "t2": Prediction(None, None, "auto", [_usage()]),
        "t3": Prediction("bug", False, "auto", [_usage()]),
    }

    def fake_predict(issue):
        return canned[issue.title]

    out = evaluate(conn, REPO, examples, ("bug", "feature", "docs", "other"), fake_predict)
    m = out["metrics"]
    assert m["label"]["parse_failures"] == 1
    assert m["label"]["accuracy"] == 2 / 3
    assert m["label"]["confusion"]["docs"][metrics.PARSE_FAIL] == 1
    # issue 1: human label wins over claude; issue 3: claude label (pred False -> wrong)
    mi = m["missing_info"]
    assert mi["n"] == 2 and mi["accuracy"] == 0.5
    assert mi["label_sources"] == {"human": 1, "claude-x": 1}
    assert mi["labeller_agreement"]["claude-x"] == {
        "n": 1,
        "agree": 0,
        "rate": 0.0,
        "disagreements": [1],
    }
    assert m["usage"]["model_seconds_total"] == 0.3
    assert m["usage"]["by_node"]["baseline"]["calls"] == 3
    assert unlabeled_bugs(examples, {1: True}) == [3]


def test_killed_run_keeps_finished_rows_and_resume_skips_them(tmp_path):
    conn = store.connect(":memory:")
    _issues(conn, (1, 2, 3))
    examples = [{"number": n, "label": "bug"} for n in (1, 2, 3)]
    classes = ("bug", "feature", "docs", "other")
    rows = tmp_path / "labels.jsonl"
    seen = []

    def predict(issue):
        seen.append(issue.number)
        return Prediction("bug", False, "auto", [_usage()])

    def killed_at_3(issue):
        if issue.number == 3:
            raise KeyboardInterrupt  # ctrl-c, or the task being stopped mid-run
        return predict(issue)

    with pytest.raises(KeyboardInterrupt):
        evaluate(conn, REPO, examples, classes, killed_at_3, checkpoint=rows)
    assert [json.loads(line)["number"] for line in rows.read_text().splitlines()] == [1, 2]

    # a hard kill can tear the line being written; that row just runs again
    with rows.open("a") as f:
        f.write('{"number": 3, "tr')
    seen.clear()
    out = evaluate(conn, REPO, examples, classes, predict, checkpoint=rows)
    assert seen == [3]
    assert [r["number"] for r in out["predictions"]] == [1, 2, 3]
    assert out["metrics"]["label"]["accuracy"] == 1.0
    # the file itself must still resume: the rerun row can't be glued onto the torn one
    assert set(load_rows(rows)) == {1, 2, 3}


def test_rows_waiting_on_answers_stay_out_of_the_checkpoint_until_answered(tmp_path):
    conn = store.connect(":memory:")
    _issues(conn, (1, 2, 3))
    examples = [{"number": n, "label": "bug"} for n in (1, 2, 3)]
    classes = ("bug", "feature", "docs", "other")
    rows = tmp_path / "labels.jsonl"
    answered = {1, 3}
    seen = []

    def predict(issue):
        seen.append(issue.number)
        usage = _usage() | {"pending": issue.number not in answered}
        return Prediction("bug", False, "auto", [usage])

    # issue 3 still runs after 2 is found waiting: one pass queues every issue's requests
    with pytest.raises(RunIncomplete) as err:
        evaluate(conn, REPO, examples, classes, predict, checkpoint=rows)
    assert err.value.pending == [2] and seen == [1, 2, 3]
    assert set(load_rows(rows)) == {1, 3}

    answered.add(2)
    seen.clear()
    out = evaluate(conn, REPO, examples, classes, predict, checkpoint=rows)
    assert seen == [2] and [r["number"] for r in out["predictions"]] == [1, 2, 3]


def test_human_route_scores_as_wrong_and_is_reported():
    conn = store.connect(":memory:")
    _issues(conn, (1, 2))
    examples = [{"number": 1, "label": "bug"}, {"number": 2, "label": "docs"}]
    canned = {
        "t1": Prediction("bug", None, "human", [_usage("classify")]),
        "t2": Prediction("docs", False, "auto", [_usage("classify")]),
    }
    out = evaluate(
        conn, REPO, examples, ("bug", "feature", "docs", "other"), lambda issue: canned[issue.title]
    )
    m = out["metrics"]
    assert m["label"]["accuracy"] == 0.5
    assert m["label"]["confusion"]["bug"][metrics.ROUTED_HUMAN] == 1
    assert m["routing"] == {"human": 1, "human_rate": 0.5, "auto_accuracy": 1.0}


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
    assert store.missing_info_labels(conn, REPO) == {1: (True, "human")}
    assert store.skipped(conn, REPO) == {2}


def test_audit_sample_is_fixed_and_from_holdout_bugs():
    split = {"holdout": [{"number": n, "label": "bug"} for n in range(50)], "dev": []}
    split["holdout"].append({"number": 99, "label": "docs"})
    first = audit_sample(split, size=20)
    assert first == audit_sample(split, size=20)
    assert len(first) == 20 and 99 not in first


def test_import_rejects_unknown_issues_and_human_source(tmp_path):
    conn = store.connect(":memory:")
    path = tmp_path / "labels.jsonl"
    path.write_text('{"number": 5, "missing": true, "reason": "no versions"}\n')
    with pytest.raises(ValueError):
        import_labels(conn, REPO, path, "human", {5})
    with pytest.raises(ValueError):
        import_labels(conn, REPO, path, "claude-x", {6})
    assert import_labels(conn, REPO, path, "claude-x", {5}) == 1
    assert store.labels_by_source(conn, REPO) == {"claude-x": {5: True}}


def test_migration_keeps_old_labels_as_human(tmp_path):
    import sqlite3

    db = tmp_path / "old.sqlite"
    old = sqlite3.connect(db)
    old.execute(
        "CREATE TABLE missing_info_labels (repo TEXT, number INTEGER, missing INTEGER, "
        "labeled_at TEXT, PRIMARY KEY (repo, number))"
    )
    old.execute("INSERT INTO missing_info_labels VALUES (?, 7, 1, 'now')", (REPO,))
    old.commit()
    old.close()
    conn = store.connect(db)
    # migrated rows were made under rubric v1, so they don't count toward the current rubric
    assert store.labels_by_source(conn, REPO, rubric="v1") == {"human": {7: True}}
    assert store.labels_by_source(conn, REPO) == {}


def test_labels_are_scoped_to_rubric_version():
    conn = store.connect(":memory:")
    store.set_missing_info(conn, REPO, 1, True, rubric="v1")
    store.set_missing_info(conn, REPO, 1, False, rubric="v2")
    assert store.missing_info_labels(conn, REPO, rubric="v1") == {1: (True, "human")}
    assert store.missing_info_labels(conn, REPO, rubric="v2") == {1: (False, "human")}


def test_holdout_blocked_until_labelled_and_audited():
    conn = store.connect(":memory:")
    split = {"holdout": [{"number": n, "label": "bug"} for n in range(3)], "dev": []}
    assert len(holdout_blockers(conn, REPO, split)) == 2
    for n in range(3):
        store.set_missing_info(conn, REPO, n, True, source="claude-x")
    assert len(holdout_blockers(conn, REPO, split)) == 1
    store.set_missing_info(conn, REPO, 0, True)
    store.set_missing_info(conn, REPO, 1, True)
    assert len(holdout_blockers(conn, REPO, split)) == 1
    # an explicit skip counts as handled, so the audit can finish
    store.add_skip(conn, REPO, 2)
    assert holdout_blockers(conn, REPO, split) == []


def test_duplicate_metrics_separate_retrieval_judge_and_false_alarms():
    from triage_agent.evals.run_eval import duplicate_metrics

    def pair(n, original, cands, dup_of, status):
        return {
            "number": n,
            "original": original,
            # same shape as a real pair row: number, score, verdict per candidate
            "dup_candidates": [{"number": c, "score": 0.9, "verdict": None} for c in cands],
            "duplicate_of": dup_of,
            "dup_status": status,
        }

    pairs = [
        pair(10, 1, [1, 2, 3], 1, "confirmed"),  # right
        pair(11, 1, [1, 2, 3], 2, "confirmed"),  # retrieved, judge picked the wrong one
        pair(12, 1, [4, 5, 6], None, "rejected"),  # never retrieved
        pair(13, 1, [1, 7, 8], None, "rejected"),  # retrieved, judge said no
    ]
    negatives = [
        {"number": 20, "duplicate_of": 9, "dup_status": "confirmed"},
        {"number": 21, "duplicate_of": None, "dup_status": "rejected"},
    ]
    m = duplicate_metrics(pairs, negatives)
    assert m["retrieved_in_candidates"] == 0.75
    assert m["recall"] == 0.25
    assert m["confirm_recall_when_retrieved"] == 1 / 3
    assert m["precision_on_pairs"] == 0.5 and m["wrong_original_on_pairs"] == 1
    assert m["false_duplicate_rate"] == 0.5 and m["false_proposals"] == [(20, 9)]
    assert m["precision_pooled"] == 1 / 3
    assert m["proposal_rate_when_original_absent"] == 0.0  # #12: original never shown, no claim


def test_duplicate_metrics_read_pre_rename_rows_and_count_absent_original_claims():
    from triage_agent.evals.run_eval import duplicate_metrics

    # old results files: "candidates", not "dup_candidates"
    pairs = [
        {
            "number": 10,
            "original": 1,
            "candidates": [2],
            "duplicate_of": 2,
            "dup_status": "confirmed",
        },
        {
            "number": 11,
            "original": 1,
            "candidates": [3],
            "duplicate_of": None,
            "dup_status": "rejected",
        },
    ]
    m = duplicate_metrics(pairs, [])
    assert m["retrieved_in_candidates"] == 0.0
    assert m["proposal_rate_when_original_absent"] == 0.5
    assert m["verdicts"] == {"none": 2}
