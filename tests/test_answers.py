"""LLM_BACKEND=subagent: requests are answered from a store that Claude Code subagents fill."""

import json

import pytest

from triage_agent.graph.state import Classification
from triage_agent.llm import answers
from triage_agent.llm.client import chat_structured

MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Title: t\n\nBody:\nb"}]


@pytest.fixture
def db(monkeypatch, tmp_path):
    path = tmp_path / "answers.sqlite"
    monkeypatch.setenv("LLM_BACKEND", "subagent")
    monkeypatch.setenv("LLM_ANSWERS_DB", str(path))
    return path


def test_unanswered_request_is_queued_and_comes_back_pending(db):
    pred, result = chat_structured(MSGS, Classification)
    assert pred is None and result.usage.pending
    chat_structured(MSGS, Classification)  # asking again doesn't queue it twice
    assert answers.status(answers.connect(db)) == {"pending": 1, "answered": 0}


def test_exported_request_answered_and_imported_is_served_from_the_store(db, tmp_path):
    chat_structured(MSGS, Classification)
    conn = answers.connect(db)
    (batch,) = answers.export(conn, tmp_path / "queue", batch_size=25, seed=0)
    line = json.loads(batch.read_text())
    assert line["messages"] == MSGS
    assert line["schema"]["properties"]["label"]["enum"] == ["bug", "feature", "docs", "other"]

    answered = batch.with_name(batch.stem + ".answers.jsonl")
    answer = {"label": "docs", "needs_human": False}
    answered.write_text(json.dumps({"key": line["key"], "answer": answer}) + "\n")
    assert answers.import_answers(conn, answered, source="subagent:test") == 1

    pred, result = chat_structured(MSGS, Classification)
    assert pred == Classification(label="docs", needs_human=False)
    assert (result.usage.model, result.usage.pending) == ("subagent:test", False)
    assert result.usage.prompt_tokens > 0  # estimated from the text: subagents report no usage
    assert answers.status(conn) == {"pending": 0, "answered": 1}


def test_an_answer_that_breaks_the_schema_counts_as_the_model_failing(db, tmp_path):
    chat_structured(MSGS, Classification)
    conn = answers.connect(db)
    (batch,) = answers.export(conn, tmp_path / "queue", batch_size=25, seed=0)
    key = json.loads(batch.read_text())["key"]
    answered = tmp_path / "a.jsonl"
    answered.write_text(json.dumps({"key": key, "answer": {"label": "enhancement"}}) + "\n")
    answers.import_answers(conn, answered, source="subagent:test")
    pred, result = chat_structured(MSGS, Classification)
    assert pred is None and not result.usage.pending  # answered, just wrong: a parse failure


def test_export_shuffles_requests_into_fixed_size_batches(db, tmp_path):
    for i in range(30):
        chat_structured([{"role": "user", "content": f"issue {i}"}], Classification)
    conn = answers.connect(db)
    batches = answers.export(conn, tmp_path / "queue", batch_size=25, seed=0)
    sizes = [len(b.read_text().splitlines()) for b in batches]
    assert sizes == [25, 5]
    order = [json.loads(x)["messages"][0]["content"] for x in batches[0].read_text().splitlines()]
    # neighbouring requests (one issue's candidates) shouldn't sit next to each other in a batch
    assert order != sorted(order, key=lambda s: int(s.split()[1]))
    assert (tmp_path / "queue" / "INSTRUCTIONS.md").exists()


def test_pending_isnt_logged_as_a_parse_failure(db, caplog):
    # 3,000 queued requests printed 3,000 bogus parse-failure warnings on the first pass
    chat_structured(MSGS, Classification)
    assert not any("llm_parse_failed" in r.getMessage() for r in caplog.records)
