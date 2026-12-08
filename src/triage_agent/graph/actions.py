"""What a reviewer approves: the drafted comment, the review proposal, and the idempotent apply.

All code. The one model call that feeds this (the tailored ask) lives in build.py's draft_reply;
everything that decides what is said and what gets written is here.
"""

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from triage_agent.data import store
from triage_agent.graph.state import Decision, TriageState
from triage_agent.text import quoted_in

# rubric criteria, in the order the rubric lists them; wording is for the reporter, not the model
MISSING_ITEMS = {
    "version": "the pytest version you are running (the output of `pytest --version`)",
    "repro": "a minimal example we can run to reproduce it: a test file or the exact commands",
    "observed": "what you see when you run it: the full output or traceback",
}
ASK_MAX_CHARS = 300
DUP_DETAIL_MAX_CHARS = 120

# anything github renders as a link, an image or hidden text. bare file names (pytest.ini,
# tests/test_x.py) must pass: naming the reporter's own files is the point of the sentence
_LINK = re.compile(
    r"[a-z][a-z0-9+.-]*://"  # any scheme with //
    r"|\b(?:mailto|javascript|data|file|tel):"  # and the common ones without
    r"|(?<![\w:])//[\w-]"  # protocol-relative
    r"|www\."
    r"|\]\("  # markdown link
    r"|\b[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}/",  # host.tld/path
    re.IGNORECASE,
)
_HTML = re.compile(r"<[!/a-z]", re.IGNORECASE)  # tags and <!-- comments -->
_ISSUE_REF = re.compile(r"(?<![\w&])#(\d+)\b")
_OTHER_REF = re.compile(r"\bGH-\d+|[\w.-]+/[\w.-]+#\d+", re.IGNORECASE)  # also issue links
_MENTION = re.compile(r"(?<![\w.])@[A-Za-z0-9-]+")


def missing_items(state: TriageState) -> list[str]:
    """Which rubric items a bug lacks. Empty unless finalize called it a bug missing info."""
    if state.get("label") != "bug" or state.get("missing_info") is not True:
        return []
    items = []
    if state.get("pytest_version") is None:
        items.append("version")
    if state.get("has_repro") is False:
        items.append("repro")
    if state.get("has_observed") is False:
        items.append("observed")
    return items


def needs_comment(state: TriageState) -> bool:
    # Q8: a comment only when there's something to ask for or point at
    return bool(missing_items(state)) or state.get("dup_status") == "confirmed"


def clean_ask(ask: str, duplicate_of: int | None) -> str | None:
    """The model's sentence, or None if it breaks a rule a reporter would see.

    a dropped sentence costs nothing: the template already says what's needed
    """
    ask = " ".join(ask.split())
    if not ask or len(ask) > ASK_MAX_CHARS:
        return None
    # links, images, hidden html and @mentions would point at or ping things nobody checked
    if any(p.search(ask) for p in (_LINK, _HTML, _MENTION, _OTHER_REF)):
        return None
    # the proposed duplicate is the only number a reviewer has a reason to have checked
    if any(int(n) != duplicate_of for n in _ISSUE_REF.findall(ask)):
        return None
    return ask


def _dup_detail(state: TriageState) -> str | None:
    # the shared detail is the model's quote; only repeat it if it really is the reporter's text
    detail = " ".join((state.get("dup_reason") or "").split()).strip("`")
    text = f"{state.get('title', '')}\n{state.get('raw_body', '')}"
    if not detail or len(detail) > DUP_DETAIL_MAX_CHARS or not quoted_in(detail, text):
        return None
    # it goes inside a code span, which keeps links and mentions inert; a backtick would end it
    if "`" in detail:
        return None
    return detail


def build_comment(state: TriageState, ask: str | None) -> str:
    parts = ["Thanks for opening this issue."]
    items = missing_items(state)
    if items:
        parts.append(
            "To look into it we need a bit more information:\n\n"
            + "\n".join(f"- {MISSING_ITEMS[i]}" for i in items)
        )
    if ask:
        parts.append(ask)
    if state.get("dup_status") == "confirmed":
        n = state["duplicate_of"]
        detail = _dup_detail(state)
        shared = f" (both mention `{detail}`)" if detail else ""
        parts.append(
            f"This is possibly a duplicate of #{n}{shared}. If it is the same problem, we'll "
            "follow up there; if not, could you say how it differs?"
        )
    return "\n\n".join(parts)


def make_proposal(state: TriageState) -> dict[str, Any]:
    """What the reviewer sees. Q12: a human-routed run proposes no label, only its reason."""
    auto = state.get("route") == "auto"
    return {
        "issue": state.get("number"),
        "title": state.get("title"),
        "label": state.get("label") if auto else None,
        "route": state.get("route"),
        "route_reason": state.get("route_reason"),
        "missing_info": state.get("missing_info"),
        "duplicate_of": state.get("duplicate_of"),
        "dup_reason": state.get("dup_reason"),
        "comment": state.get("proposed_comment"),
    }


def idempotency_key(repo: str, issue: int | None, run_id: str, action: str, payload: str) -> str:
    # an issue number makes the same write on the same issue one row, whichever run asked for it;
    # pasted text has no issue, so its writes are scoped to the run
    target = f"{repo}#{issue}" if issue is not None else f"{repo}@run:{run_id}"
    return hashlib.sha256(f"{target}\n{action}\n{payload}".encode()).hexdigest()


def decision_errors(proposal: dict[str, Any], decision: Decision) -> list[str]:
    """Choices that name nothing: approving a label or comment the agent didn't propose."""
    errors = []
    if decision.label == "approve" and proposal["label"] is None:
        errors.append("no label was proposed: reject it or name a class")
    if decision.comment == "approve" and proposal["comment"] is None:
        errors.append("no comment was proposed: reject it or send {text}")
    return errors


@dataclass(frozen=True)
class Planned:
    action: str
    payload: str | None  # None: the reviewer rejected it
    source: str = "agent"
    draft: str | None = None  # the agent's version, when the reviewer replaced it


def _plan_one(action: str, proposed: str | None, choice: str | None, own: str | None):
    """`choice` is "approve" or "reject"; otherwise `own` is the reviewer's value. kept apart so
    a comment edit that reads "reject" is still an edit."""
    if choice == "reject":
        return Planned(action, None) if proposed is not None else None
    if choice == "approve":
        return Planned(action, proposed) if proposed is not None else None
    if own == proposed:
        return Planned(action, own)
    return Planned(action, own, "edited", proposed)


def planned_actions(proposal: dict[str, Any], decision: Decision) -> list[Planned]:
    label, comment = decision.label, decision.comment
    if label in ("approve", "reject"):
        label_plan = _plan_one("label", proposal["label"], label, None)
    else:
        label_plan = _plan_one("label", proposal["label"], None, label)
    if isinstance(comment, str):
        comment_plan = _plan_one("comment", proposal["comment"], comment, None)
    else:
        comment_plan = _plan_one("comment", proposal["comment"], None, comment.text)
    return [p for p in (label_plan, comment_plan) if p is not None]


def apply_decision(
    conn: sqlite3.Connection,
    *,
    repo: str,
    issue: int | None,
    run_id: str,
    proposal: dict[str, Any],
    decision: Decision,
) -> list[dict[str, Any]]:
    """Write approved actions. Safe to call again: a repeated write is ignored, not duplicated."""
    applied = []
    for p in planned_actions(proposal, decision):
        if p.payload is None:
            applied.append({"action": p.action, "status": "rejected"})
            continue
        key = idempotency_key(repo, issue, run_id, p.action, p.payload)
        row = store.ActionRow(key, repo, issue, p.action, p.payload, run_id, p.source, p.draft)
        written = store.insert_action(conn, row)
        applied.append(
            {
                "action": p.action,
                "status": "applied" if written else "duplicate_ignored",
                "payload": p.payload,
                "source": p.source,
                "idempotency_key": key,
            }
        )
    return applied
