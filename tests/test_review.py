"""The served graph: pause at review, survive a restart, apply each approved write exactly once."""

import sqlite3
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from tests.test_graph import BUG, COMPLETE, ScriptedCompletions
from triage_agent.data import store
from triage_agent.graph.build import (
    APPLY,
    CHECK_MISSING,
    CLASSIFY,
    DRAFT,
    RECURSION_LIMIT,
    REVIEW,
    build_graph,
)

REPO = "pytest-dev/pytest"
NO_VERSION_BUG = "```python\ndef test(): ...\n```\nTraceback: KeyError"


@pytest.fixture
def paths(tmp_path):
    return SimpleNamespace(
        checkpoints=str(tmp_path / "checkpoints.sqlite"), actions=str(tmp_path / "triage.sqlite")
    )


def served(paths, completions=None):
    """A fresh saver connection and a freshly compiled graph: what an api restart gives you."""
    completions = completions or ScriptedCompletions([])  # any model call would fail the test
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    saver = SqliteSaver(sqlite3.connect(paths.checkpoints, check_same_thread=False))
    return build_graph(client, review=True, actions_db=paths.actions, checkpointer=saver)


def config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": RECURSION_LIMIT}


def start(graph, run_id="run-1", body=NO_VERSION_BUG, number=99):
    inputs = {
        "run_id": run_id,
        "repo": REPO,
        "title": "fixture teardown crashes",
        "raw_body": body,
        "created_at": "2024-01-01T00:00:00Z",
        "number": number,
    }
    graph.invoke(inputs, config(run_id))
    return config(run_id)


def rows(paths) -> list[dict]:
    conn = store.connect(paths.actions)
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM actions ORDER BY id")]
    finally:
        conn.close()


def started(paths, **kw):
    completions = ScriptedCompletions([BUG], [COMPLETE])
    graph = served(paths, completions)
    cfg = start(graph, **kw)
    return graph, cfg, completions


APPROVE_ALL = {"label": "approve", "comment": "approve"}


def test_run_pauses_at_review_with_the_proposal_and_writes_nothing(paths):
    graph, cfg, completions = started(paths)
    assert completions.calls == [CLASSIFY, CHECK_MISSING, DRAFT]
    snap = graph.get_state(cfg)
    assert snap.next == (REVIEW,)
    proposal = snap.interrupts[0].value
    assert proposal["label"] == "bug" and proposal["route"] == "auto"
    assert proposal["missing_info"] is True and "pytest --version" in proposal["comment"]
    assert rows(paths) == []


def test_restart_at_review_resumes_and_applies_once(paths):
    _, cfg, _ = started(paths)
    # "restart": new connection, new compiled graph, a model that must not be called again
    graph = served(paths)
    graph.invoke(Command(resume=APPROVE_ALL), cfg)
    written = rows(paths)
    assert [(r["action"], r["source"], r["issue"], r["run_id"]) for r in written] == [
        ("label", "agent", 99, "run-1"),
        ("comment", "agent", 99, "run-1"),
    ]
    assert written[0]["payload"] == "bug"
    snap = graph.get_state(cfg)
    assert snap.next == () and [a["status"] for a in snap.values["applied"]] == ["applied"] * 2

    # the same decision again, after yet another restart: the run is finished, nothing runs
    served(paths).invoke(Command(resume=APPROVE_ALL), cfg)
    assert len(rows(paths)) == 2


def test_apply_running_again_writes_nothing_new(paths):
    # the guarantee behind a crash inside apply_actions: re-running it hits the unique key
    graph, cfg, _ = started(paths)
    graph.invoke(Command(resume=APPROVE_ALL), cfg)
    graph.update_state(cfg, None, as_node=REVIEW)  # rewind to just before apply_actions
    assert graph.get_state(cfg).next == (APPLY,)
    graph.invoke(None, cfg)
    assert len(rows(paths)) == 2
    assert [a["status"] for a in graph.get_state(cfg).values["applied"]] == [
        "duplicate_ignored"
    ] * 2


def test_a_second_run_on_the_same_issue_does_not_repeat_the_same_write(paths):
    graph, cfg, _ = started(paths)
    graph.invoke(Command(resume=APPROVE_ALL), cfg)
    graph2 = served(paths, ScriptedCompletions([BUG], [COMPLETE]))
    cfg2 = start(graph2, run_id="run-2")
    graph2.invoke(Command(resume=APPROVE_ALL), cfg2)
    assert len(rows(paths)) == 2
    assert {a["status"] for a in graph2.get_state(cfg2).values["applied"]} == {"duplicate_ignored"}


def test_edited_comment_and_replaced_label_keep_the_agent_draft(paths):
    graph, cfg, _ = started(paths)
    draft = graph.get_state(cfg).interrupts[0].value["comment"]
    graph.invoke(Command(resume={"label": "docs", "comment": {"text": "Which pytest?"}}), cfg)
    label, comment = rows(paths)
    assert (label["payload"], label["source"], label["draft"]) == ("docs", "edited", "bug")
    assert (comment["payload"], comment["source"], comment["draft"]) == (
        "Which pytest?",
        "edited",
        draft,
    )


def test_reject_writes_nothing(paths):
    graph, cfg, _ = started(paths)
    graph.invoke(Command(resume={"label": "reject", "comment": "reject"}), cfg)
    assert rows(paths) == []
    assert graph.get_state(cfg).values["applied"] == [
        {"action": "label", "status": "rejected"},
        {"action": "comment", "status": "rejected"},
    ]


def test_human_routed_run_proposes_no_label_but_the_reviewer_can_set_one(paths):
    completions = ScriptedCompletions(['{"label": "bug", "needs_human": true}'])
    graph = served(paths, completions)
    cfg = start(graph)
    proposal = graph.get_state(cfg).interrupts[0].value
    assert (proposal["label"], proposal["route"], proposal["comment"]) == (None, "human", None)
    assert proposal["route_reason"] == "classifier asked for a human"
    graph.invoke(Command(resume={"label": "feature", "comment": "reject"}), cfg)
    (row,) = rows(paths)
    assert (row["payload"], row["source"], row["draft"]) == ("feature", "edited", None)


def test_crash_mid_run_resumes_after_the_last_finished_node(paths):
    class FailsOnce(ScriptedCompletions):
        def create(self, **kwargs):
            if self.calls == [CLASSIFY]:  # the first call after classify, once
                self.calls.append("crashed")
                raise ConnectionError("model server went away")
            return super().create(**kwargs)

    completions = FailsOnce([BUG], [COMPLETE])
    graph = served(paths, completions)
    with pytest.raises(ConnectionError):
        start(graph)
    assert graph.get_state(config("run-1")).next == (CHECK_MISSING,)
    # same thread, no new input: continue from the checkpoint after classify
    graph.invoke(None, config("run-1"))
    assert completions.calls.count(CLASSIFY) == 1
    assert graph.get_state(config("run-1")).next == (REVIEW,)


@pytest.mark.parametrize("word", ["approve", "reject"])
def test_an_edit_that_reads_like_a_choice_is_still_an_edit(paths, word):
    graph, cfg, _ = started(paths)
    graph.invoke(Command(resume={"label": "reject", "comment": {"text": word}}), cfg)
    (row,) = rows(paths)
    assert (row["action"], row["payload"], row["source"]) == ("comment", word, "edited")
