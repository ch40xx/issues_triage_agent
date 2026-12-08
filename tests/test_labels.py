import pytest

from triage_agent.data.labels import CONFLICT, ground_truth, load_label_map, map_to_class
from triage_agent.data.store import Issue, TypeEvent

LM = load_label_map()


@pytest.mark.parametrize(
    ("labels", "issue_type", "expected"),
    [
        (["type: bug"], None, "bug"),
        (["type: regression", "type: bug"], None, "bug"),
        (["type: proposal"], None, "feature"),
        (["type: bug", "type: backward compatibility"], None, "bug"),
        (["type: deprecation"], None, "other"),
        (["type: question"], None, "other"),
        (["type: bug", "type: docs"], None, CONFLICT),
        ([], "Feature", "feature"),
        (["type: bug"], "Feature", CONFLICT),
        (["topic: fixtures"], None, None),
    ],
)
def test_map_to_class(labels, issue_type, expected):
    assert map_to_class(labels, issue_type, LM) == expected


def make_issue(**overrides) -> Issue:
    fields = {
        "repo": "pytest-dev/pytest",
        "number": 1,
        "title": "t",
        "body": "b",
        "state": "closed",
        "state_reason": "completed",
        "created_at": "2026-01-01T00:00:00Z",
        "closed_at": "2026-01-02T00:00:00Z",
        "author": "reporter",
        "author_type": "User",
        "author_association": "NONE",
        "labels": ("type: bug",),
        "issue_type": None,
    }
    return Issue(**{**fields, **overrides})


def labeled(name: str, actor: str, actor_type: str = "User") -> TypeEvent:
    return TypeEvent("label", name, actor, actor_type, "2026-01-01T01:00:00Z")


def test_maintainer_applied_label_counts():
    assert ground_truth(make_issue(), [labeled("type: bug", "maint")], LM) == ("bug", "ok")


def test_author_applied_label_does_not_count():
    got = ground_truth(make_issue(), [labeled("type: bug", "reporter")], LM)
    assert got == (None, "author_or_bot_labeled")


def test_bot_applied_label_does_not_count():
    got = ground_truth(make_issue(), [labeled("type: bug", "triage[bot]", "Bot")], LM)
    assert got == (None, "author_or_bot_labeled")


def test_label_removed_later_does_not_count():
    issue = make_issue(labels=("type: docs",))
    events = [labeled("type: bug", "maint"), labeled("type: docs", "maint")]
    assert ground_truth(issue, events, LM) == ("docs", "ok")


def test_issue_type_needs_non_author_event():
    issue = make_issue(labels=(), issue_type="Bug")
    by_author = TypeEvent("issue_type", None, "reporter", "User", None)
    by_maint = TypeEvent("issue_type", None, "maint", "User", None)
    assert ground_truth(issue, [by_author], LM)[0] is None
    assert ground_truth(issue, [by_maint], LM) == ("bug", "ok")


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"state": "open"}, "open"),
        ({"author_association": "MEMBER"}, "maintainer_author"),
        ({"labels": ("type: bug", "type: docs")}, "conflict"),
        ({"labels": ()}, "no_type"),
    ],
)
def test_exclusions(overrides, reason):
    events = [labeled("type: bug", "maint"), labeled("type: docs", "maint")]
    assert ground_truth(make_issue(**overrides), events, LM) == (None, reason)
