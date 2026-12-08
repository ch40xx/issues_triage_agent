"""The approval flow over http, on a scripted model and tmp databases."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tests.test_graph import BUG, COMPLETE, ScriptedCompletions
from tests.test_review import NO_VERSION_BUG, REPO, served
from triage_agent.api.main import Service, create_app
from triage_agent.data import store
from triage_agent.graph.prompts import CLASSIFY_SYSTEM


def add_issue(path: str, number: int, title: str, body: str) -> None:
    conn = store.connect(path)
    store.upsert_issue(
        conn,
        store.Issue(
            repo=REPO,
            number=number,
            title=title,
            body=body,
            state="open",
            state_reason=None,
            created_at="2024-03-01T00:00:00Z",
            closed_at=None,
            author="someone",
            author_type="User",
            author_association="NONE",
            labels=(),
            issue_type=None,
        ),
    )
    conn.commit()  # upserts leave the commit to the caller
    conn.close()


@pytest.fixture
def api(tmp_path):
    paths = SimpleNamespace(
        checkpoints=str(tmp_path / "checkpoints.sqlite"), actions=str(tmp_path / "triage.sqlite")
    )
    add_issue(paths.actions, 12446, "fixture teardown crashes", NO_VERSION_BUG)
    # enough scripted answers for two bug runs
    completions = ScriptedCompletions([BUG, BUG], [COMPLETE, COMPLETE])
    graph = served(paths, completions)
    client = TestClient(create_app(Service(graph, paths.actions)))
    return SimpleNamespace(client=client, paths=paths, completions=completions)


def action_rows(api) -> list[dict]:
    conn = store.connect(api.paths.actions)
    rows = [dict(r) for r in conn.execute("SELECT * FROM actions ORDER BY id")]
    conn.close()
    return rows


def test_full_flow_triage_list_decide_read(api):
    resp = api.client.post("/triage", json={"number": 12446})
    assert resp.status_code == 200, resp.text
    run = resp.json()
    assert run["status"] == "pending" and run["issue"] == 12446
    assert run["proposal"]["label"] == "bug" and "pytest --version" in run["proposal"]["comment"]

    pending = api.client.get("/runs", params={"status": "pending"}).json()
    assert [r["run_id"] for r in pending] == [run["run_id"]]

    resp = api.client.post(
        f"/runs/{run['run_id']}/decision",
        json={"label": "approve", "comment": {"text": "Which pytest version is this?"}},
    )
    assert resp.status_code == 200, resp.text
    done = resp.json()
    assert done["status"] == "done"
    assert [(a["action"], a["status"], a["source"]) for a in done["applied"]] == [
        ("label", "applied", "agent"),
        ("comment", "applied", "edited"),
    ]
    assert api.client.get("/runs", params={"status": "pending"}).json() == []
    got = api.client.get(f"/runs/{run['run_id']}").json()
    assert got["decision"]["label"] == "approve" and got["proposal"]["label"] == "bug"
    assert len(action_rows(api)) == 2


def test_pasted_text_run_has_no_issue_number(api):
    resp = api.client.post("/triage", json={"title": "crash", "body": NO_VERSION_BUG})
    run = resp.json()
    assert (resp.status_code, run["issue"], run["status"]) == (200, None, "pending")
    api.client.post(
        f"/runs/{run['run_id']}/decision", json={"label": "approve", "comment": "approve"}
    )
    assert {r["issue"] for r in action_rows(api)} == {None}


def test_pending_runs_are_listed_oldest_first(api):
    first = api.client.post("/triage", json={"number": 12446}).json()["run_id"]
    second = api.client.post("/triage", json={"title": "t", "body": NO_VERSION_BUG}).json()
    pending = api.client.get("/runs", params={"status": "pending"}).json()
    assert [r["run_id"] for r in pending] == [first, second["run_id"]]


def test_resent_decision_is_a_conflict_and_writes_nothing(api):
    run_id = api.client.post("/triage", json={"number": 12446}).json()["run_id"]
    decision = {"label": "approve", "comment": "approve"}
    assert api.client.post(f"/runs/{run_id}/decision", json=decision).status_code == 200
    resp = api.client.post(f"/runs/{run_id}/decision", json=decision)
    assert resp.status_code == 409 and "done" in resp.json()["detail"]
    assert len(action_rows(api)) == 2


def test_unknown_run_and_unknown_issue_are_404(api):
    assert api.client.get("/runs/nope").status_code == 404
    decision = {"label": "approve", "comment": "approve"}
    assert api.client.post("/runs/nope/decision", json=decision).status_code == 404
    assert api.client.post("/triage", json={"number": 1}).status_code == 404


@pytest.mark.parametrize(
    "decision",
    [
        {"label": "wontfix", "comment": "approve"},  # not a class
        {"label": "approve", "comment": {"text": ""}},
        {"label": "approve", "comment": {"text": "  \n "}},
        {"label": "approve"},  # every action needs a choice
    ],
)
def test_invalid_decision_is_422_and_the_run_stays_pending(api, decision):
    run_id = api.client.post("/triage", json={"number": 12446}).json()["run_id"]
    assert api.client.post(f"/runs/{run_id}/decision", json=decision).status_code == 422
    assert api.client.get(f"/runs/{run_id}").json()["status"] == "pending"


def test_approving_something_that_was_not_proposed_is_422(api):
    api.completions.answers[CLASSIFY_SYSTEM] = ['{"label": "bug", "needs_human": true}']
    run = api.client.post("/triage", json={"number": 12446}).json()
    assert run["proposal"]["label"] is None and run["proposal"]["comment"] is None
    resp = api.client.post(
        f"/runs/{run['run_id']}/decision", json={"label": "approve", "comment": "reject"}
    )
    assert resp.status_code == 422 and "no label was proposed" in resp.text


def test_triage_request_needs_exactly_one_source(api):
    assert api.client.post("/triage", json={}).status_code == 422
    both = {"number": 12446, "title": "t"}
    assert api.client.post("/triage", json=both).status_code == 422


def test_subagent_backend_cannot_serve(api, monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "subagent")
    resp = api.client.post("/triage", json={"number": 12446})
    assert resp.status_code == 503 and "eval-only" in resp.json()["detail"]


def test_a_run_without_a_checkpoint_is_not_done(api):
    # the runs row is written before the graph's first checkpoint: mid-request, or a crash
    conn = store.connect(api.paths.actions)
    store.add_run(conn, "early", REPO, 12446, "t")
    conn.close()
    assert api.client.get("/runs/early").json()["status"] == "incomplete"
    assert api.client.get("/runs", params={"status": "done"}).json() == []


def env_for(monkeypatch, triage_db, checkpoint_db):
    monkeypatch.setenv("TRIAGE_DB", str(triage_db))
    monkeypatch.setenv("CHECKPOINT_DB", str(checkpoint_db))
    monkeypatch.setenv("LLM_BACKEND", "local")


def test_real_startup_serves_health_and_builds_the_service_on_first_use(tmp_path, monkeypatch):
    # no embeddings in a fresh db: duplicate search is off, the api still works
    env_for(monkeypatch, tmp_path / "triage.sqlite", tmp_path / "ckpt" / "checkpoints.sqlite")
    with TestClient(create_app()) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/runs").json() == []
    assert (tmp_path / "ckpt").is_dir()


def test_unwritable_data_dir_keeps_health_up_and_explains_on_use(tmp_path, monkeypatch):
    # the container's user can't create /app/data; that must not take /health down with it
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    env_for(monkeypatch, locked / "data" / "triage.sqlite", locked / "data" / "ckpt.sqlite")
    try:
        with TestClient(create_app()) as client:
            assert client.get("/health").status_code == 200
            resp = client.get("/runs")
            assert resp.status_code == 503 and "triage service" in resp.json()["detail"]
    finally:
        locked.chmod(0o700)
