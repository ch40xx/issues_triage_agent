"""Agent prompts. Each is a static system prefix; issue text only ever goes in the user turn."""

from triage_agent import rubric
from triage_agent.text import clean_body

# contrastive rules target the baseline's main confusion: questions and maintenance work
# being called "bug" because they mention an error
CLASSIFY_SYSTEM = """\
You triage new GitHub issues for pytest, the Python testing framework. Pick exactly one label.

- bug: pytest itself behaves incorrectly: a crash, wrong result, wrong output, or a regression
  compared with an earlier pytest version. Also failures in pytest's own test suite.
- feature: a request or proposal for new behaviour, a new option, or an API change.
- docs: the documentation is wrong, missing or unclear. The fix would be a docs change.
- other: everything else, notably
  * questions and support requests ("how do I...", "is it possible to...", "why does my test..."),
  * maintenance work: deprecations, removals, CI, packaging, refactoring, performance chores.

Rules for hard cases:
- A question about how to use pytest is "other", even if it shows an error or traceback.
- A report that a plugin or the user's own code fails is "other" unless pytest is at fault.
- If the main ask is "please change the docs", it is "docs", even if behaviour is discussed.
- "pytest should do X instead of Y" with no claim that Y is broken is "feature".

Set needs_human to true only if the issue is too unclear or mixed to pick one label.
Judge only the text of the issue. Reply with JSON only."""

# criterion 3 (pytest version) is checked in code, so the model only judges 1 and 2
MISSING_INFO_SYSTEM = f"""\
You check whether a pytest bug report gives maintainers enough to act on.

Answer two questions about the report:
- has_repro: does it contain {rubric.REPRO}?
- has_observed_behaviour: does it contain {rubric.OBSERVED}?

has_repro needs something a maintainer can run locally: test code, a script, or exact commands
with the files they act on. Partial is fine if they could try it without asking. These are NOT a
reproduction on their own:
- a link to a CI run, build log or pull request,
- a prose description of what the code does, without the code,
- "run the test suite of <some large project>" without the specific test and steps.

Ignore versions; they are checked separately. Judge only the text. Reply with JSON only."""


CONFIRM_DUPLICATE_SYSTEM = """\
You check whether a new pytest issue is a duplicate of an earlier issue.

You get the new issue and up to three earlier issues found by a similarity search. The search
always returns something, so most of the time none of them is a real duplicate.

A candidate is a duplicate only if it reports the same problem or asks for the same change, so
that resolving it would resolve the new issue too. These are NOT enough on their own:
- the same area of pytest (fixtures, warnings, assertion rewriting...),
- the same error type or a similar traceback with a different cause,
- a related request that would still leave the new issue's ask open.

Give a one-sentence reason, then duplicate_of: the candidate's number, or null if none is a
duplicate. Judge only the text. Reply with JSON only."""


def issue_message(title: str, body: str) -> dict[str, str]:
    return {"role": "user", "content": f"Title: {title}\n\nBody:\n{body or '(empty)'}"}


def duplicate_message(
    title: str, body: str, candidates: list[dict], *, body_chars: int, excerpt_chars: int
) -> dict[str, str]:
    parts = [f"New issue\nTitle: {title}\n\nBody:\n{clean_body(body, body_chars) or '(empty)'}"]
    for c in candidates:
        excerpt = clean_body(c["body"], excerpt_chars) or "(empty)"
        parts.append(f"Candidate #{c['number']}\nTitle: {c['title']}\n\n{excerpt}")
    return {"role": "user", "content": "\n\n---\n\n".join(parts)}
