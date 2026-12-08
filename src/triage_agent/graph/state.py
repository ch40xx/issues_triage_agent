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
    "rejected",  # llm saw the candidates and said none is a duplicate
    "invalid",  # unparseable, or named a number that wasn't a candidate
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


class DuplicateCheck(BaseModel):
    # reason first: the model commits to an argument before the answer, and the maintainer
    # needs the one-liner anyway
    reason: str = Field(description="one short sentence")
    duplicate_of: int | None = Field(
        description="number of the candidate this issue duplicates, or null if none does"
    )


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
