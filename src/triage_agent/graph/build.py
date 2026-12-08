"""The triage graph:

prepare → find_duplicates → [strong match: confirm_duplicate] → classify
        → [bug: check_version → check_missing_info] → finalize

Deterministic nodes: prepare, find_duplicates, check_version, budget_exceeded, finalize, routing.
LLM nodes (one judgement each): confirm_duplicate, classify, check_missing_info.
"""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from triage_agent.dups.search import Retriever
from triage_agent.graph.prompts import (
    CLASSIFY_SYSTEM,
    CONFIRM_DUPLICATE_SYSTEM,
    MISSING_INFO_SYSTEM,
    duplicate_message,
    issue_message,
)
from triage_agent.graph.state import (
    Classification,
    DuplicateCheck,
    MissingInfoCheck,
    Route,
    TriageState,
)
from triage_agent.llm.client import ChatResult, chat_structured
from triage_agent.text import clean_body
from triage_agent.versions import find_pytest_version

MAX_CLASSIFY_ATTEMPTS = 2  # first try + one retry on a parse failure
# longest legal path is 8 steps (prepare, find_duplicates, confirm_duplicate, classify x2,
# check_version, check_missing_info, finalize); the limit leaves headroom but still stops any
# accidental loop fast
RECURSION_LIMIT = 12
# prompt + completion tokens over every model call in one run (ADR 0010). checked before each
# llm call, so a run can overshoot by at most one call
RUN_TOKEN_BUDGET = 10_000
DUP_K = 3  # candidates shown to the confirm step
DUP_THRESHOLD = 0.0  # cosine of the best candidate needed to spend a confirm call (ADR 0009)
DUP_BODY_CHARS = 3000  # the new issue, in the confirm prompt
DUP_EXCERPT_CHARS = 600  # each candidate, in the confirm prompt

PREPARE, FIND_DUPS, CONFIRM_DUP, CLASSIFY, CHECK_VERSION, CHECK_MISSING = (
    "prepare",
    "find_duplicates",
    "confirm_duplicate",
    "classify",
    "check_version",
    "check_missing_info",
)
BUDGET_STOP, FINALIZE = "budget_exceeded", "finalize"


@dataclass(frozen=True)
class AgentResult:
    label: str | None
    missing_info: bool | None
    route: Route
    route_reason: str
    usages: list[dict[str, Any]] = field(default_factory=list)
    duplicate_of: int | None = None
    dup_reason: str | None = None
    dup_status: str = "disabled"
    dup_candidates: list[dict[str, Any]] = field(default_factory=list)


def _usage_record(node: str, result: ChatResult) -> dict[str, Any]:
    return {"node": node, **result.usage.model_dump()}


def prompt_sha256() -> str:
    schemas = [
        Classification.model_json_schema(),
        MissingInfoCheck.model_json_schema(),
        DuplicateCheck.model_json_schema(),
    ]
    payload = (
        CLASSIFY_SYSTEM
        + MISSING_INFO_SYSTEM
        + CONFIRM_DUPLICATE_SYSTEM
        + json.dumps(schemas, sort_keys=True)
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def tokens_used(state: TriageState) -> int:
    return sum(u["prompt_tokens"] + u["completion_tokens"] for u in state.get("usages", []))


def build_graph(
    client: OpenAI | None = None,
    *,
    retriever: Retriever | None = None,
    dup_threshold: float = DUP_THRESHOLD,
    token_budget: int = RUN_TOKEN_BUDGET,
):
    def guard(state: TriageState, llm_node: str) -> str:
        """Every edge into an llm node goes through here: over budget means stop, not call."""
        return BUDGET_STOP if tokens_used(state) >= token_budget else llm_node

    def prepare(state: TriageState) -> dict:
        return {"body": clean_body(state["raw_body"]), "classify_attempts": 0, "usages": []}

    def find_duplicates(state: TriageState) -> dict:
        if retriever is None:
            return {"dup_candidates": [], "dup_status": "disabled"}
        res = retriever.search(
            state["title"],
            state["raw_body"],
            before=state["created_at"],
            k=DUP_K,
            exclude=state.get("number"),
        )
        candidates = [
            {"number": c.number, "title": c.title, "body": c.body, "score": round(c.score, 4)}
            for c in res.candidates
        ]
        update: dict[str, Any] = {"dup_candidates": candidates}
        if res.usage is not None:
            update["usages"] = [res.usage]
        if not candidates:
            update["dup_status"] = "no_candidates"
        elif candidates[0]["score"] < dup_threshold:
            update["dup_status"] = "below_threshold"
        return update

    def confirm_duplicate(state: TriageState) -> dict:
        candidates = state["dup_candidates"]
        messages = [
            {"role": "system", "content": CONFIRM_DUPLICATE_SYSTEM},
            duplicate_message(
                state["title"],
                state["raw_body"],
                candidates,
                body_chars=DUP_BODY_CHARS,
                excerpt_chars=DUP_EXCERPT_CHARS,
            ),
        ]
        pred, result = chat_structured(messages, DuplicateCheck, max_tokens=120, client=client)
        update: dict[str, Any] = {"usages": [_usage_record(CONFIRM_DUP, result)]}
        if pred is None:
            return update | {"dup_status": "invalid"}
        if pred.duplicate_of is None:
            return update | {"dup_status": "rejected", "dup_reason": pred.reason}
        if pred.duplicate_of not in {c["number"] for c in candidates}:
            # a number the model wasn't shown is a hallucination, never a proposal
            return update | {"dup_status": "invalid", "dup_reason": pred.reason}
        return update | {
            "dup_status": "confirmed",
            "duplicate_of": pred.duplicate_of,
            "dup_reason": pred.reason,
        }

    def budget_exceeded(state: TriageState) -> dict:
        update: dict[str, Any] = {"budget_exceeded": True}
        if "dup_status" not in state:
            update["dup_status"] = "skipped_budget"
        return update

    def classify(state: TriageState) -> dict:
        messages = [
            {"role": "system", "content": CLASSIFY_SYSTEM},
            issue_message(state["title"], state["body"]),
        ]
        pred, result = chat_structured(messages, Classification, max_tokens=60, client=client)
        update = {
            "classify_attempts": state["classify_attempts"] + 1,
            "usages": [_usage_record(CLASSIFY, result)],
            "classify_failed": pred is None,
        }
        if pred is not None:
            update |= {"label": pred.label, "needs_human": pred.needs_human}
        return update

    def check_version(state: TriageState) -> dict:
        # raw body, not the truncated one: pip list output often sits at the very end
        return {"pytest_version": find_pytest_version(f"{state['title']}\n{state['raw_body']}")}

    def check_missing_info(state: TriageState) -> dict:
        messages = [
            {"role": "system", "content": MISSING_INFO_SYSTEM},
            issue_message(state["title"], state["body"]),
        ]
        pred, result = chat_structured(messages, MissingInfoCheck, max_tokens=40, client=client)
        update: dict[str, Any] = {
            "usages": [_usage_record(CHECK_MISSING, result)],
            "missing_check_failed": pred is None,
        }
        if pred is not None:
            update |= {"has_repro": pred.has_repro, "has_observed": pred.has_observed_behaviour}
        return update

    def finalize(state: TriageState) -> dict:
        if state.get("budget_exceeded"):
            route, reason = "human", "token budget exceeded"
        elif state.get("classify_failed"):
            route, reason = "human", "classify output invalid after retry"
        elif state.get("needs_human"):
            route, reason = "human", "classifier asked for a human"
        elif state.get("missing_check_failed"):
            route, reason = "human", "missing-info output invalid"
        else:
            route, reason = "auto", "ok"

        missing: bool | None = None  # unknown: no label, or the check didn't produce an answer
        if state.get("label") == "bug":
            if not state.get("missing_check_failed") and "has_repro" in state:
                missing = (
                    state.get("pytest_version") is None
                    or not state["has_repro"]
                    or not state["has_observed"]
                )
        elif state.get("label") is not None:
            # same convention as the baseline: only bugs can be missing info
            missing = False
        return {"missing_info": missing, "route": route, "route_reason": reason}

    def after_find(state: TriageState) -> str:
        # find_duplicates only sets a status when there's nothing worth confirming
        return guard(state, CLASSIFY if "dup_status" in state else CONFIRM_DUP)

    def after_confirm(state: TriageState) -> str:
        return guard(state, CLASSIFY)

    def after_classify(state: TriageState) -> str:
        if state["classify_failed"]:
            if state["classify_attempts"] < MAX_CLASSIFY_ATTEMPTS:
                return guard(state, CLASSIFY)
            return FINALIZE
        if state.get("needs_human") or state.get("label") != "bug":
            return FINALIZE
        return CHECK_VERSION

    def after_version(state: TriageState) -> str:
        return guard(state, CHECK_MISSING)

    g = StateGraph(TriageState)
    g.add_node(PREPARE, prepare)
    g.add_node(FIND_DUPS, find_duplicates)
    g.add_node(CONFIRM_DUP, confirm_duplicate)
    g.add_node(CLASSIFY, classify)
    g.add_node(CHECK_VERSION, check_version)
    g.add_node(CHECK_MISSING, check_missing_info)
    g.add_node(BUDGET_STOP, budget_exceeded)
    g.add_node(FINALIZE, finalize)
    g.add_edge(START, PREPARE)
    g.add_edge(PREPARE, FIND_DUPS)
    g.add_conditional_edges(FIND_DUPS, after_find, [CONFIRM_DUP, CLASSIFY, BUDGET_STOP])
    g.add_conditional_edges(CONFIRM_DUP, after_confirm, [CLASSIFY, BUDGET_STOP])
    g.add_conditional_edges(
        CLASSIFY, after_classify, [CLASSIFY, CHECK_VERSION, FINALIZE, BUDGET_STOP]
    )
    g.add_conditional_edges(CHECK_VERSION, after_version, [CHECK_MISSING, BUDGET_STOP])
    g.add_edge(CHECK_MISSING, FINALIZE)
    g.add_edge(BUDGET_STOP, FINALIZE)
    g.add_edge(FINALIZE, END)
    return g.compile()


def triage(
    title: str,
    body: str,
    *,
    created_at: str | None = None,
    number: int | None = None,
    graph=None,
    client: OpenAI | None = None,
    recursion_limit: int = RECURSION_LIMIT,
) -> AgentResult:
    """`created_at` defaults to now (a live issue); evals pass the issue's own date."""
    graph = graph or build_graph(client)
    inputs = {
        "title": title,
        "raw_body": body,
        "created_at": created_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "number": number,
    }
    try:
        final = graph.invoke(inputs, {"recursion_limit": recursion_limit})
    except GraphRecursionError:
        # the step cap is a stop condition, not a crash: hand the issue to a person
        return AgentResult(None, None, "human", "step limit reached")
    return AgentResult(
        label=final.get("label"),
        missing_info=final.get("missing_info"),
        route=final["route"],
        route_reason=final["route_reason"],
        usages=final.get("usages", []),
        duplicate_of=final.get("duplicate_of"),
        dup_reason=final.get("dup_reason"),
        dup_status=final.get("dup_status", "disabled"),
        # bodies stay out of the result: number, title and score are what a reviewer scans
        dup_candidates=[
            {k: c[k] for k in ("number", "title", "score")} for c in final.get("dup_candidates", [])
        ],
    )
