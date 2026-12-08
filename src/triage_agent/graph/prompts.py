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


# one candidate per call: the 3-at-once prompt over-claimed whether or not the original was shown
CONFIRM_DUPLICATE_SYSTEM = """\
You check whether a new pytest issue is a duplicate of one earlier issue.

The earlier issue was found by a similarity search, which always returns something. Most of the
time it is not a real duplicate.

First, shared_detail: copy from the new issue the most specific thing that the earlier issue
mentions too, such as an exact error message, an option or flag, a function, fixture, hook or
config name. Copy it exactly, at most one line. If they share only a general area of pytest,
leave it empty.

Then one verdict:
- "same": the same problem or the same requested change. Resolving the earlier issue would
  resolve the new one, and a maintainer would close the new issue and point to it.
- "related": overlapping topic, symptom or code, but the new issue would stay open.
- "different": unrelated.

These are NOT enough for "same" on their own:
- the same area of pytest (fixtures, warnings, assertion rewriting...),
- the same error type or a similar traceback with a different cause,
- a related request that would still leave the new issue's ask open.
If unsure between "same" and "related", choose "related". Judge only the text. Reply with JSON
only."""


def issue_message(title: str, body: str) -> dict[str, str]:
    return {"role": "user", "content": f"Title: {title}\n\nBody:\n{body or '(empty)'}"}


def pair_message(
    title: str, body: str, candidate: dict, *, body_chars: int, excerpt_chars: int
) -> dict[str, str]:
    new = clean_body(body, body_chars) or "(empty)"
    earlier = clean_body(candidate["body"], excerpt_chars) or "(empty)"
    return {
        "role": "user",
        "content": f"New issue\nTitle: {title}\n\nBody:\n{new}\n\n---\n\n"
        f"Earlier issue #{candidate['number']}\nTitle: {candidate['title']}\n\n{earlier}",
    }


# the reply around this sentence is a code template: it already thanks the reporter, lists what's
# missing in general terms and points at any possible duplicate. the model only makes the ask
# concrete, so it's only called when something is missing
DRAFT_ASK_SYSTEM = """\
You help a pytest maintainer reply to a new bug report. The reply already thanks the reporter and
lists, in general terms, what is missing. Write ONE sentence that makes the ask specific to this
report: point at their own code, command, error or setup where that helps.

Rules:
- one sentence, at most 40 words, phrased as a polite request or question to the reporter;
- no links, no @mentions, no issue numbers;
- do not guess the cause, promise a fix, or thank them again.
Reply with JSON only."""


def draft_message(title: str, body: str, missing: list[str]) -> dict[str, str]:
    return {
        "role": "user",
        "content": f"Missing from the report: {'; '.join(missing)}\n\n"
        f"Title: {title}\n\nBody:\n{body or '(empty)'}",
    }
