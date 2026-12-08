"""Graph state and the structured outputs of the three LLM nodes."""

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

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


class TriageState(TypedDict, total=False):
    # input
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
    # every node appends its own record, so a run keeps a per-node token/latency trail
    usages: Annotated[list[dict[str, Any]], operator.add]
