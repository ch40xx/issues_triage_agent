"""What a served run looks like from outside: its status and proposal, read from the checkpoint.

Shared by the http api and the mcp server, so both mean the same thing by "pending" (ADR 0012).
"""

from typing import Any, Literal

from pydantic import BaseModel

from triage_agent.graph.actions import make_proposal
from triage_agent.graph.build import RECURSION_LIMIT

RunStatus = Literal["pending", "done", "incomplete"]


class RunView(BaseModel):
    run_id: str
    status: RunStatus
    issue: int | None
    title: str
    started_at: str
    proposal: dict[str, Any] | None = None
    decision: dict[str, Any] | None = None
    applied: list[dict[str, Any]] = []


def run_config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": RECURSION_LIMIT}


def run_status(snapshot) -> RunStatus:
    if snapshot.interrupts:
        return "pending"
    # stopped part-way (the model server died): the checkpoint holds every finished node. no
    # values at all means no checkpoint yet (still starting, or died first), which is not "done"
    return "incomplete" if snapshot.next or not snapshot.values else "done"


def run_view(graph: Any, run: dict) -> RunView:
    """`run` is a row of the runs table; `graph` is compiled with the checkpointer that holds it."""
    snap = graph.get_state(run_config(run["run_id"]))
    status = run_status(snap)
    if status == "pending":
        proposal = snap.interrupts[0].value
    else:
        proposal = make_proposal(snap.values) if status == "done" else None
    return RunView(
        **{k: v for k, v in run.items() if k != "repo"},
        status=status,
        proposal=proposal,
        decision=snap.values.get("decision"),
        applied=snap.values.get("applied", []),
    )
