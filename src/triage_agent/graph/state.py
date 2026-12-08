"""Graph state and the structured outputs of the two LLM nodes."""

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

IssueClass = Literal["bug", "feature", "docs", "other"]
Route = Literal["auto", "human"]


class Classification(BaseModel):
    label: IssueClass
    needs_human: bool = Field(
        description="true only if the issue is too unclear or mixed to pick one label"
    )


class MissingInfoCheck(BaseModel):
    has_repro: bool
    has_observed_behaviour: bool


class TriageState(TypedDict, total=False):
    # input
    title: str
    raw_body: str
    # prepare
    body: str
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
    # finalize
    missing_info: bool | None
    route: Route
    route_reason: str
    # every node appends its own record, so a run keeps a per-node token/latency trail
    usages: Annotated[list[dict[str, Any]], operator.add]
