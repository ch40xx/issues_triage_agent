"""The triage graph:

prepare → find_duplicates → [strong match: confirm_duplicate, once per candidate] → classify
        → [bug: check_version → check_missing_info] → finalize → draft_reply
        → [served graph only: human_review (pause) → apply_actions]

Deterministic nodes: prepare, find_duplicates, check_version, budget_exceeded, finalize,
apply_actions, routing. LLM nodes (one judgement each): confirm_duplicate, classify,
check_missing_info, and draft_reply's optional sentence. human_review waits for a person.
"""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from openai import APIError, OpenAI

from triage_agent.data import store
from triage_agent.dups.search import Retriever
from triage_agent.graph import actions
from triage_agent.graph.prompts import (
    CLASSIFY_SYSTEM,
    CONFIRM_DUPLICATE_SYSTEM,
    DRAFT_ASK_SYSTEM,
    MISSING_INFO_SYSTEM,
    draft_message,
    issue_message,
    pair_message,
)
from triage_agent.graph.state import (
    Classification,
    Decision,
    DraftAsk,
    MissingInfoCheck,
    PairJudgement,
    Route,
    TriageState,
)
from triage_agent.llm.client import ChatResult, chat_structured
from triage_agent.text import clean_body, quoted_in
from triage_agent.versions import find_pytest_version

MAX_CLASSIFY_ATTEMPTS = 2  # first try + one retry on a parse failure
DUP_K = 3  # candidates judged by the confirm step, one call each
DUP_THRESHOLD = 0.0  # cosine of the best candidate needed to spend confirm calls (ADR 0009)
# both sides of each confirm prompt get the length the embeddings saw (title+body1500): the new
# issue now goes into DUP_K prompts instead of one, and 3000 chars x 3 pushed runs at the budget
DUP_BODY_CHARS = 1500
DUP_EXCERPT_CHARS = 1500
CONFIRM_MAX_TOKENS = 160  # a one-line quote + verdict
# thinking spends max_tokens on reasoning first; too small a cap returns "" (M0 learnings)
CONFIRM_THINKING_MAX_TOKENS = 2048
DRAFT_MAX_TOKENS = 120  # one sentence of at most 40 words, in a json wrapper


def recursion_limit_for(dup_k: int) -> int:
    # longest legal path: prepare, find_duplicates, confirm_duplicate x dup_k, classify x2,
    # check_version, check_missing_info, finalize, draft_reply, human_review, apply_actions.
    # headroom, but any accidental loop stops fast
    return 7 + dup_k + 4 + 3


RECURSION_LIMIT = recursion_limit_for(DUP_K)
# prompt + completion tokens over every model call in one run (ADR 0010). checked before each
# llm call, so a run can overshoot by at most one call
RUN_TOKEN_BUDGET = 10_000

PREPARE, FIND_DUPS, CONFIRM_DUP, CLASSIFY, CHECK_VERSION, CHECK_MISSING = (
    "prepare",
    "find_duplicates",
    "confirm_duplicate",
    "classify",
    "check_version",
    "check_missing_info",
)
BUDGET_STOP, FINALIZE = "budget_exceeded", "finalize"
DRAFT, REVIEW, APPLY = "draft_reply", "human_review", "apply_actions"


# what a reviewer scans per candidate; bodies stay out of results
CANDIDATE_FIELDS = (
    "number",
    "title",
    "score",
    "verdict",
    "shared_detail",
    "detail_in_new",
    "detail_in_candidate",
)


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
    proposed_comment: str | None = None
    draft_status: str = "none"


def _usage_record(node: str, result: ChatResult) -> dict[str, Any]:
    return {"node": node, **result.usage.model_dump()}


def prompt_sha256() -> str:
    schemas = [
        Classification.model_json_schema(),
        MissingInfoCheck.model_json_schema(),
        PairJudgement.model_json_schema(),
        DraftAsk.model_json_schema(),
    ]
    payload = (
        CLASSIFY_SYSTEM
        + MISSING_INFO_SYSTEM
        + CONFIRM_DUPLICATE_SYSTEM
        + DRAFT_ASK_SYSTEM
        + json.dumps(schemas, sort_keys=True)
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def decide_duplicate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Candidates are in score order, so two "same" verdicts resolve to the closer match."""
    if all(c.get("verdict") is None for c in candidates):
        return {"dup_status": "invalid"}
    same = [c for c in candidates if c.get("verdict") == "same"]
    if not same:
        return {"dup_status": "rejected"}
    return {
        "dup_status": "confirmed",
        "duplicate_of": same[0]["number"],
        "dup_reason": same[0]["shared_detail"] or None,
    }


def usage_tokens(u: dict[str, Any]) -> int:
    return u["prompt_tokens"] + u["completion_tokens"] + u.get("unreported_reasoning_tokens", 0)


def tokens_used(state: TriageState) -> int:
    return sum(usage_tokens(u) for u in state.get("usages", []))


def build_graph(
    client: OpenAI | None = None,
    *,
    retriever: Retriever | None = None,
    dup_threshold: float = DUP_THRESHOLD,
    token_budget: int = RUN_TOKEN_BUDGET,
    dup_k: int = DUP_K,
    confirm_thinking: bool = False,
    dups_only: bool = False,
    review: bool = False,
    actions_db: str | Path | None = None,
    checkpointer=None,
):
    """`dups_only` stops after the duplicate decision: the duplicate-pair eval scores nothing else,
    and labelling those issues cost ~25% of a run's tokens for answers nobody read.

    `review` adds the human gate and the apply step (the served graph). Evals leave it off: a
    pause needs a person, and an eval run has none (ADR 0012). It needs a checkpointer, since the
    paused state must outlive the request, and the db that holds the actions table.
    """
    if review and (checkpointer is None or actions_db is None):
        raise ValueError("review=True needs a checkpointer and actions_db")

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
            k=dup_k,
            exclude=state.get("number"),
        )
        candidates = [
            {"number": c.number, "title": c.title, "body": c.body, "score": round(c.score, 4)}
            for c in res.candidates
        ]
        update: dict[str, Any] = {"dup_candidates": candidates, "dup_index": 0}
        if res.usage is not None:
            update["usages"] = [res.usage]
        if not candidates:
            update["dup_status"] = "no_candidates"
        elif candidates[0]["score"] < dup_threshold:
            update["dup_status"] = "below_threshold"
        return update

    def confirm_duplicate(state: TriageState) -> dict:
        """Judge one candidate; the graph loops back here until every candidate is judged."""
        i = state["dup_index"]
        candidates = list(state["dup_candidates"])
        c = candidates[i]
        messages = [
            {"role": "system", "content": CONFIRM_DUPLICATE_SYSTEM},
            pair_message(
                state["title"],
                state["raw_body"],
                c,
                body_chars=DUP_BODY_CHARS,
                excerpt_chars=DUP_EXCERPT_CHARS,
            ),
        ]
        pred, result = chat_structured(
            messages,
            PairJudgement,
            max_tokens=CONFIRM_THINKING_MAX_TOKENS if confirm_thinking else CONFIRM_MAX_TOKENS,
            thinking=confirm_thinking,
            client=client,
        )
        if pred is None:
            # an unparseable judgement on one candidate leaves the others standing
            candidates[i] = c | {"verdict": None}
        else:
            shown_new = f"{state['title']}\n{clean_body(state['raw_body'], DUP_BODY_CHARS)}"
            shown_old = f"{c['title']}\n{clean_body(c['body'], DUP_EXCERPT_CHARS)}"
            candidates[i] = c | {
                "verdict": pred.verdict,
                "shared_detail": pred.shared_detail,
                # recorded, not yet enforced: dev decides whether "same" needs a checked quote
                "detail_in_new": quoted_in(pred.shared_detail, shown_new),
                "detail_in_candidate": quoted_in(pred.shared_detail, shown_old),
            }
        update: dict[str, Any] = {
            "usages": [_usage_record(CONFIRM_DUP, result)],
            "dup_candidates": candidates,
            "dup_index": i + 1,
        }
        if i + 1 == len(candidates):
            update |= decide_duplicate(candidates)
        return update

    def budget_exceeded(state: TriageState) -> dict:
        update: dict[str, Any] = {"budget_exceeded": True}
        # also a stop part-way through the candidates: a partial look is not a "rejected"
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

    def draft_reply(state: TriageState) -> dict:
        """Code writes the reply; the model may add one sentence that makes the missing-info ask
        specific to this report."""
        if not actions.needs_comment(state):
            return {"proposed_comment": None, "draft_status": "none"}
        missing = [actions.MISSING_ITEMS[i] for i in actions.missing_items(state)]
        if not missing:
            # duplicate only: the template already asks how it differs, and the first real draft
            # showed the model's sentence just repeating that question
            return {
                "proposed_comment": actions.build_comment(state, None),
                "draft_status": "template_only",
            }
        if tokens_used(state) >= token_budget:
            # the template alone is a complete reply, so over budget drops the sentence, not the run
            return {
                "proposed_comment": actions.build_comment(state, None),
                "draft_status": "ask_skipped_budget",
            }
        messages = [
            {"role": "system", "content": DRAFT_ASK_SYSTEM},
            draft_message(state["title"], state["body"], missing),
        ]
        try:
            pred, result = chat_structured(
                messages, DraftAsk, max_tokens=DRAFT_MAX_TOKENS, client=client
            )
        except APIError:
            # the sentence is optional: losing it beats losing a run that already did the
            # judging (an incomplete run can't be resumed from the api)
            return {
                "proposed_comment": actions.build_comment(state, None),
                "draft_status": "ask_failed",
            }
        if pred is None:
            ask, status = None, "ask_invalid"
        else:
            ask = actions.clean_ask(pred.ask, state.get("duplicate_of"))
            status = "with_ask" if ask else "ask_dropped"
        return {
            "proposed_comment": actions.build_comment(state, ask),
            "draft_status": status,
            "usages": [_usage_record(DRAFT, result)],
        }

    def human_review(state: TriageState) -> dict:
        # interrupt() is the first line on purpose: on resume this node runs again from the top,
        # so anything above it would run twice
        answer = interrupt(actions.make_proposal(state))
        return {"decision": Decision.model_validate(answer).model_dump()}

    def apply_actions(state: TriageState) -> dict:
        # its own node, so a crash here re-runs only this, and the unique key makes that harmless
        conn = store.connect(actions_db)
        try:
            applied = actions.apply_decision(
                conn,
                repo=state["repo"],
                issue=state.get("number"),
                run_id=state["run_id"],
                proposal=actions.make_proposal(state),
                decision=Decision.model_validate(state["decision"]),
            )
        finally:
            conn.close()
        return {"applied": applied}

    def after_finalize(state: TriageState) -> str:
        return END if dups_only else DRAFT

    def after_draft(state: TriageState) -> str:
        return REVIEW if review else END

    def after_dups(state: TriageState) -> str:
        return FINALIZE if dups_only else guard(state, CLASSIFY)

    def after_find(state: TriageState) -> str:
        # find_duplicates only sets a status when there's nothing worth confirming
        return after_dups(state) if "dup_status" in state else guard(state, CONFIRM_DUP)

    def after_confirm(state: TriageState) -> str:
        if state["dup_index"] < len(state["dup_candidates"]):
            return guard(state, CONFIRM_DUP)
        return after_dups(state)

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
    g.add_node(DRAFT, draft_reply)
    if review:
        g.add_node(REVIEW, human_review)
        g.add_node(APPLY, apply_actions)
    g.add_edge(START, PREPARE)
    g.add_edge(PREPARE, FIND_DUPS)
    g.add_conditional_edges(FIND_DUPS, after_find, [CONFIRM_DUP, CLASSIFY, BUDGET_STOP, FINALIZE])
    g.add_conditional_edges(
        CONFIRM_DUP, after_confirm, [CONFIRM_DUP, CLASSIFY, BUDGET_STOP, FINALIZE]
    )
    g.add_conditional_edges(
        CLASSIFY, after_classify, [CLASSIFY, CHECK_VERSION, FINALIZE, BUDGET_STOP]
    )
    g.add_conditional_edges(CHECK_VERSION, after_version, [CHECK_MISSING, BUDGET_STOP])
    g.add_edge(CHECK_MISSING, FINALIZE)
    g.add_edge(BUDGET_STOP, FINALIZE)
    g.add_conditional_edges(FINALIZE, after_finalize, [DRAFT, END])
    g.add_conditional_edges(DRAFT, after_draft, [REVIEW, END] if review else [END])
    if review:
        g.add_edge(REVIEW, APPLY)
        g.add_edge(APPLY, END)
    return g.compile(checkpointer=checkpointer)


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
        dup_candidates=[
            {k: c.get(k) for k in CANDIDATE_FIELDS} for c in final.get("dup_candidates", [])
        ],
        proposed_comment=final.get("proposed_comment"),
        draft_status=final.get("draft_status", "none"),
    )
