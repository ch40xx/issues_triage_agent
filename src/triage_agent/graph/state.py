"""Graph state, the structured outputs of the four LLM nodes, and the reviewer's decision."""

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field, StringConstraints

IssueClass = Literal["bug", "feature", "docs", "other"]
Route = Literal["auto", "human"]
DupStatus = Literal[
    "disabled",  # no retriever: duplicate search is off
    "no_candidates",  # nothing earlier to compare with
    "below_threshold",  # best match too weak to spend an llm call on
    "confirmed",
    "rejected",  # llm judged the candidates and said none is a duplicate
    "invalid",  # no candidate got a parseable judgement
    "skipped_budget",
]


class Classification(BaseModel):
    label: IssueClass
    needs_human: bool = Field(
        description="true only if the issue is too unclear or mixed to pick one label"
    )


class MissingInfoCheck(BaseModel):
    has_repro: bool
    has_observed_behaviour: bool


Verdict = Literal["same", "related", "different"]


class PairJudgement(BaseModel):
    """One new issue against one candidate.

    one call per candidate (ADR 0009, iteration 3): shown three at once, the 9b model said
    "duplicate" on 54% of dev pairs whose original wasn't even among them; a single pair
    can't be "the best of three".
    """

    # evidence first: the model has to name something concrete before it can say "same", and
    # code checks the quote really occurs in both texts
    shared_detail: str = Field(
        description="the most specific thing both issues share, copied from the new issue, or empty"
    )
    # a "related" bucket: with only duplicate-or-null, the 9b model called near-misses duplicates
    verdict: Verdict


class DraftAsk(BaseModel):
    # one sentence: the template around it is code, so the model can't drop or invent a section
    ask: str


ReviewChoice = Literal["approve", "reject"]


class CommentEdit(BaseModel):
    # stripped first, so a blank edit is a 422 and not an approved empty comment
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Decision(BaseModel):
    """One choice per proposed action (ADR 0012): a class name replaces the label, text replaces
    the comment."""

    label: ReviewChoice | IssueClass
    comment: ReviewChoice | CommentEdit


DraftStatus = Literal[
    "none",  # nothing to ask for: no comment drafted
    "template_only",  # duplicate only: the template's own question is the ask, no call
    "with_ask",  # template + the model's sentence
    "ask_dropped",  # the sentence failed a guard; template alone
    "ask_invalid",  # unparseable reply; template alone
    "ask_failed",  # the model call errored (server down, timeout); template alone
    "ask_skipped_budget",  # run already over budget; template alone, no call
]


class TriageState(TypedDict, total=False):
    # input
    run_id: str | None  # served runs only: recorded with every applied action
    repo: str
    title: str
    raw_body: str
    created_at: str  # duplicate search only sees issues opened before this
    number: int | None  # the issue itself, excluded from its own candidates
    # prepare
    body: str
    # find_duplicates (code) + confirm_duplicate (llm)
    dup_candidates: list[dict[str, Any]]
    dup_index: int  # next candidate for confirm_duplicate to judge
    duplicate_of: int | None
    dup_reason: str | None
    dup_status: DupStatus
    # classify
    label: IssueClass | None
    needs_human: bool
    classify_attempts: int
    classify_failed: bool
    # check_version (code) + check_missing_info (llm)
    pytest_version: str | None
    has_repro: bool | None
    has_observed: bool | None
    missing_check_failed: bool
    budget_exceeded: bool
    # finalize
    missing_info: bool | None
    route: Route
    route_reason: str
    # draft_reply (code template + at most one llm sentence)
    proposed_comment: str | None
    draft_status: DraftStatus
    # human_review (served graph only) + apply_actions
    decision: dict[str, Any]
    applied: list[dict[str, Any]]
    # every node appends its own record, so a run keeps a per-node token/latency trail
    usages: Annotated[list[dict[str, Any]], operator.add]
