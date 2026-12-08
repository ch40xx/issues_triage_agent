"""The triage graph: prepare → classify → [bug: check_version → check_missing_info] → finalize.

Deterministic nodes: prepare, check_version, finalize, and all routing.
LLM nodes (one judgement each): classify, check_missing_info.
"""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from triage_agent.graph.prompts import CLASSIFY_SYSTEM, MISSING_INFO_SYSTEM, issue_message
from triage_agent.graph.state import Classification, MissingInfoCheck, Route, TriageState
from triage_agent.llm.client import ChatResult, chat_structured
from triage_agent.text import clean_body
from triage_agent.versions import find_pytest_version

MAX_CLASSIFY_ATTEMPTS = 2  # first try + one retry on a parse failure
# longest legal path is 6 steps (prepare, classify x2, check_version, check_missing_info,
# finalize); the limit leaves headroom but still stops any accidental loop fast
RECURSION_LIMIT = 12

PREPARE, CLASSIFY, CHECK_VERSION, CHECK_MISSING, FINALIZE = (
    "prepare",
    "classify",
    "check_version",
    "check_missing_info",
    "finalize",
)


@dataclass(frozen=True)
class AgentResult:
    label: str | None
    missing_info: bool | None
    route: Route
    route_reason: str
    usages: list[dict[str, Any]] = field(default_factory=list)


def _usage_record(node: str, result: ChatResult) -> dict[str, Any]:
    return {"node": node, **result.usage.model_dump()}


def prompt_sha256() -> str:
    schemas = [Classification.model_json_schema(), MissingInfoCheck.model_json_schema()]
    payload = CLASSIFY_SYSTEM + MISSING_INFO_SYSTEM + json.dumps(schemas, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def build_graph(client: OpenAI | None = None):
    def prepare(state: TriageState) -> dict:
        return {"body": clean_body(state["raw_body"]), "classify_attempts": 0, "usages": []}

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
        if state.get("classify_failed"):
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

    def after_classify(state: TriageState) -> str:
        if state["classify_failed"]:
            return CLASSIFY if state["classify_attempts"] < MAX_CLASSIFY_ATTEMPTS else FINALIZE
        if state.get("needs_human") or state.get("label") != "bug":
            return FINALIZE
        return CHECK_VERSION

    g = StateGraph(TriageState)
    g.add_node(PREPARE, prepare)
    g.add_node(CLASSIFY, classify)
    g.add_node(CHECK_VERSION, check_version)
    g.add_node(CHECK_MISSING, check_missing_info)
    g.add_node(FINALIZE, finalize)
    g.add_edge(START, PREPARE)
    g.add_edge(PREPARE, CLASSIFY)
    g.add_conditional_edges(CLASSIFY, after_classify, [CLASSIFY, CHECK_VERSION, FINALIZE])
    g.add_edge(CHECK_VERSION, CHECK_MISSING)
    g.add_edge(CHECK_MISSING, FINALIZE)
    g.add_edge(FINALIZE, END)
    return g.compile()


def triage(
    title: str,
    body: str,
    *,
    graph=None,
    client: OpenAI | None = None,
    recursion_limit: int = RECURSION_LIMIT,
) -> AgentResult:
    graph = graph or build_graph(client)
    try:
        final = graph.invoke(
            {"title": title, "raw_body": body}, {"recursion_limit": recursion_limit}
        )
    except GraphRecursionError:
        # the step cap is a stop condition, not a crash: hand the issue to a person
        return AgentResult(None, None, "human", "step limit reached")
    return AgentResult(
        label=final.get("label"),
        missing_info=final.get("missing_info"),
        route=final["route"],
        route_reason=final["route_reason"],
        usages=final.get("usages", []),
    )
