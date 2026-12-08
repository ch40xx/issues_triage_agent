"""HTTP api: triage an issue, show the proposal, apply what a reviewer approves (ADR 0012).

Every served run pauses at human_review; its state lives in the checkpoint db, so a pending run
survives an api restart. Approved writes go to the local actions table only.
"""

import json
import logging
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import openai
from fastapi import Depends, FastAPI, HTTPException, Request
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, model_validator

from triage_agent.config import get_settings
from triage_agent.data import store
from triage_agent.dups.index import DEFAULT_RECIPE
from triage_agent.dups.search import EmbeddingRetriever
from triage_agent.graph.actions import decision_errors, make_proposal
from triage_agent.graph.build import RECURSION_LIMIT, build_graph
from triage_agent.graph.state import Decision

# message-only format: the llm client already emits one json object per line
logging.basicConfig(level=logging.INFO, format="%(message)s")
# httpx logs every request at info as plain text, which breaks the one-json-per-line log
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

REPO = "pytest-dev/pytest"
RunStatus = Literal["pending", "done", "incomplete"]


@dataclass
class Service:
    graph: Any  # compiled with review=True and a checkpointer
    db_path: str  # issues + runs + actions
    repo: str = REPO
    # one local model on one gpu: runs go one at a time anyway, and holding the lock across
    # "is it pending?" and the resume means two decisions for one run can't both apply
    lock: threading.Lock = field(default_factory=threading.Lock)


def default_service() -> Service:
    s = get_settings()
    conn = store.connect(s.triage_db)
    try:
        retriever = EmbeddingRetriever(conn, REPO, DEFAULT_RECIPE, s.embed_model)
    except RuntimeError as exc:  # no embeddings built: triage still works, without duplicates
        logger.warning(json.dumps({"event": "duplicate_search_off", "reason": str(exc)}))
        retriever = None
    finally:
        conn.close()  # the retriever holds the corpus in memory
    Path(s.checkpoint_db).parent.mkdir(parents=True, exist_ok=True)
    # the saver locks around its own connection, so sharing it across request threads is safe
    saver = SqliteSaver(sqlite3.connect(s.checkpoint_db, check_same_thread=False))
    graph = build_graph(
        retriever=retriever, review=True, actions_db=s.triage_db, checkpointer=saver
    )
    return Service(graph, s.triage_db)


class TriageRequest(BaseModel):
    """A stored issue by number (as opened, at its own date) or pasted text (as of now)."""

    number: int | None = None
    title: str | None = None
    body: str = ""

    @model_validator(mode="after")
    def one_source(self):
        if (self.number is None) == (self.title is None):
            raise ValueError("send either {number} or {title, body}")
        return self


class RunView(BaseModel):
    run_id: str
    status: RunStatus
    issue: int | None
    title: str
    started_at: str
    proposal: dict[str, Any] | None = None
    decision: dict[str, Any] | None = None
    applied: list[dict[str, Any]] = []


_build_lock = threading.Lock()


def get_service(request: Request) -> Service:
    # built on first use, not at startup: /health has to answer even when the data dir is
    # unwritable or missing (a container without its volume), and say why on real requests
    state = request.app.state
    with _build_lock:
        if getattr(state, "service", None) is None:
            try:
                state.service = default_service()
            except (OSError, sqlite3.Error) as exc:
                raise HTTPException(503, f"cannot start the triage service: {exc}") from exc
    return state.service


# fastapi fills this per request; tests swap the whole service via create_app(service)
Svc = Annotated[Service, Depends(get_service)]


def _config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": RECURSION_LIMIT}


def _status(snapshot) -> RunStatus:
    if snapshot.interrupts:
        return "pending"
    # stopped part-way (the model server died): the checkpoint holds every finished node. no
    # values at all means no checkpoint yet (still starting, or died first), which is not "done"
    return "incomplete" if snapshot.next or not snapshot.values else "done"


def _view(svc: Service, run: dict) -> RunView:
    snap = svc.graph.get_state(_config(run["run_id"]))
    status = _status(snap)
    if status == "pending":
        proposal = snap.interrupts[0].value
    else:
        proposal = make_proposal(snap.values) if status == "done" else None
    return RunView(
        **run,
        status=status,
        proposal=proposal,
        decision=snap.values.get("decision"),
        applied=snap.values.get("applied", []),
    )


def _run_or_404(conn: sqlite3.Connection, run_id: str) -> dict:
    run = store.get_run(conn, run_id)
    if run is None:
        raise HTTPException(404, f"no run {run_id}")
    run.pop("repo")
    return run


def _invoke(svc: Service, run_id: str, payload: Any) -> None:
    try:
        svc.graph.invoke(payload, _config(run_id))
    except openai.APIError as exc:
        # finished nodes are checkpointed; the run shows as incomplete instead of vanishing
        raise HTTPException(502, f"run {run_id} stopped: model call failed ({exc})") from exc


def create_app(service: Service | None = None) -> FastAPI:
    app = FastAPI(title="triage-agent")
    app.state.service = service

    @app.get("/health")
    def health() -> dict[str, str]:
        # liveness only; ollama being down shouldn't make the api look dead
        return {"status": "ok"}

    @app.post("/triage")
    def triage(req: TriageRequest, svc: Svc) -> RunView:
        if get_settings().llm_backend == "subagent":
            # subagent answers arrive in batches, long after this request would have timed out
            raise HTTPException(503, "LLM_BACKEND=subagent is eval-only; serve with local")
        conn = store.connect(svc.db_path)
        try:
            if req.number is not None:
                issue = store.get_issue(conn, svc.repo, req.number)
                if issue is None:
                    raise HTTPException(404, f"issue {req.number} is not in the store")
                title, body, created_at = issue.title, issue.body, issue.created_at
            else:
                title, body = req.title, req.body
                created_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            run_id = uuid.uuid4().hex
            inputs = {
                "run_id": run_id,
                "repo": svc.repo,
                "title": title,
                "raw_body": body,
                "created_at": created_at,
                "number": req.number,
            }
            with svc.lock:
                store.add_run(conn, run_id, svc.repo, req.number, title)
                logger.info(json.dumps({"event": "run_started", "run_id": run_id}))
                _invoke(svc, run_id, inputs)
            return _view(svc, _run_or_404(conn, run_id))
        finally:
            conn.close()

    @app.get("/runs")
    def list_runs(svc: Svc, status: RunStatus | None = None) -> list[RunView]:
        """Oldest first: the review queue has no timeout, so the oldest waits longest (Q11)."""
        conn = store.connect(svc.db_path)
        try:
            views = [_view(svc, _run_or_404(conn, r["run_id"])) for r in store.all_runs(conn)]
        finally:
            conn.close()
        return [v for v in views if status is None or v.status == status]

    @app.get("/runs/{run_id}")
    def get_run(run_id: str, svc: Svc) -> RunView:
        conn = store.connect(svc.db_path)
        try:
            return _view(svc, _run_or_404(conn, run_id))
        finally:
            conn.close()

    @app.post("/runs/{run_id}/decision")
    def decide(run_id: str, decision: Decision, svc: Svc) -> RunView:
        conn = store.connect(svc.db_path)
        try:
            run = _run_or_404(conn, run_id)
            with svc.lock:
                snap = svc.graph.get_state(_config(run_id))
                if (status := _status(snap)) != "pending":
                    raise HTTPException(409, f"run {run_id} is {status}, not pending")
                if errors := decision_errors(snap.interrupts[0].value, decision):
                    raise HTTPException(422, errors)
                _invoke(svc, run_id, Command(resume=decision.model_dump()))
                logger.info(json.dumps({"event": "decision_applied", "run_id": run_id}))
            return _view(svc, run)
        finally:
            conn.close()

    return app


app = create_app()
