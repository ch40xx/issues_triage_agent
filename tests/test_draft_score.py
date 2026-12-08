import json

import pytest

from triage_agent.data import store
from triage_agent.evals import draft_score as ds

RUN = "agent-holdout-x"


def issue(number: int, title: str) -> store.Issue:
    return store.Issue(
        "r",
        number,
        title,
        "body",
        "closed",
        None,
        "2024-01-01",
        None,
        "u",
        "User",
        "NONE",
        (),
        None,
    )


@pytest.fixture
def conn(tmp_path):
    c = store.connect(tmp_path / "t.sqlite")
    for n, t in ((1, "crash"), (2, "same crash"), (3, "docs typo")):
        store.upsert_issue(c, issue(n, t))
    return c


ROWS = [
    {
        "number": 2,
        "proposed_comment": "Thanks. dup of #1",
        "duplicate_of": 1,
        "draft_status": "template_only",
    },
    {"number": 3, "proposed_comment": None, "duplicate_of": None},
]
SCORES = {"warranted": True, "accurate": True, "ask_adds_value": None, "sendable": False}


def test_only_rows_with_a_comment_are_drafts():
    assert [r["number"] for r in ds.drafts({"predictions": ROWS})] == [2]


def test_item_shows_the_named_original(conn):
    it = ds.item(conn, "r", ROWS[0])
    assert it["original"]["number"] == 1 and it["has_ask"] is False


def test_original_found_in_corpus_only(conn):
    store.upsert_corpus_issue(conn, issue(7, "old crash"))
    row = {**ROWS[0], "duplicate_of": 7}
    assert ds.item(conn, "r", row)["original"]["title"] == "old crash"
    with pytest.raises(LookupError):
        ds.item(conn, "r", {**ROWS[0], "duplicate_of": 99})


def test_import_round_trip_and_rejects_unknown(conn, tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text(json.dumps({"number": 2, **SCORES}) + "\n")
    assert ds.import_scores(conn, RUN, path, "claude", {2}) == 1
    assert ds.scores_by_source(conn, RUN)["claude"][2] == {
        "warranted": 1,
        "accurate": 1,
        "ask_adds_value": None,
        "sendable": 0,
    }
    with pytest.raises(ValueError, match="no draft"):
        ds.import_scores(conn, RUN, path, "claude", {9})
    with pytest.raises(ValueError, match="name the model"):
        ds.import_scores(conn, RUN, path, store.HUMAN, {2})


def test_non_bool_score_rejected(conn):
    with pytest.raises(ValueError, match="warranted"):
        ds.save(conn, RUN, 2, "claude", {**SCORES, "warranted": "yes"}, None)


def test_audit_loop_never_shows_model_scores(conn):
    ds.save(conn, RUN, 2, "claude", {**SCORES, "sendable": True}, "model reason")
    shown: list[str] = []
    answers = iter(["y", "n", "-", "y"])
    done = ds.score_loop(
        conn, RUN, [ds.item(conn, "r", ROWS[0])], lambda _: next(answers), shown.append
    )
    assert done == 1
    assert not any("model reason" in s for s in shown)
    summary = ds.summarize(ds.scores_by_source(conn, RUN), 1)
    agr = summary["human_agreement"]["claude"]
    assert agr["n"] == 1 and agr["warranted"] == 1.0 and agr["accurate"] == 0.0
    assert summary["by_source"]["human"]["ask_adds_value"] == {"rate": None, "n": 0}


def test_audit_sample_is_fixed():
    nums = list(range(40))
    assert ds.audit_sample(nums) == ds.audit_sample(list(reversed(nums)))
    assert len(ds.audit_sample(nums)) == ds.AUDIT_SIZE
