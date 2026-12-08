"""Single-prompt baseline (decision Q7): one LLM call, no tools, no duplicate candidates.

LLM call site justification: issue type and missing-info are judgment calls on free text;
there's no deterministic rule that reads "is this a bug or a feature request?" reliably.
"""

import hashlib
import json
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, Field

from triage_agent.llm.client import ChatResult, chat_structured
from triage_agent.text import clean_body

IssueClass = Literal["bug", "feature", "docs", "other"]


class BaselinePrediction(BaseModel):
    label: IssueClass
    missing_info: bool = Field(
        description="Only meaningful for bugs: true if the report lacks repro, observed behaviour "
        "or versions."
    )


# stable prefix: identical across issues, so a hosted model could cache it
SYSTEM_PROMPT = """\
You triage new GitHub issues for pytest, the Python testing framework.

Classify the issue into exactly one label:
- bug: pytest behaves incorrectly, crashes, regressed, or its own test suite is broken.
- feature: a request or proposal for new behaviour, options or API changes.
- docs: documentation is wrong, missing or unclear.
- other: questions, support requests, and maintenance work (deprecations, CI, refactoring,
  performance) that is not a bug, feature or docs issue.

Also decide missing_info. For a bug report, missing_info is true if it lacks ANY of:
1. a runnable reproduction (a code snippet or the commands that trigger it),
2. the observed behaviour (a traceback, error output, or a description of what went wrong),
3. the pytest and Python versions.
For anything that is not a bug, set missing_info to false.

Judge only the text of the issue. Reply with JSON only."""


def build_messages(title: str, body: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Title: {title}\n\nBody:\n{clean_body(body) or '(empty)'}"},
    ]


def prompt_sha256() -> str:
    # schema is part of the prompt the model sees, so it's part of the hash
    schema = json.dumps(BaselinePrediction.model_json_schema(), sort_keys=True)
    return hashlib.sha256((SYSTEM_PROMPT + schema).encode()).hexdigest()


def predict(
    title: str, body: str, *, client: OpenAI | None = None
) -> tuple[BaselinePrediction | None, ChatResult]:
    return chat_structured(
        build_messages(title, body), BaselinePrediction, max_tokens=100, client=client
    )
