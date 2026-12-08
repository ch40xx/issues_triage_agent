import json

import httpx
import pytest

from triage_agent.data.github import (
    DuplicateMark,
    GitHub,
    duplicate_from_comments,
    duplicate_from_maintainer_comments,
    next_link,
    rate_limit_wait,
    resolve_marks,
)


def gh_with(handler, sleeps=None):
    return GitHub(
        "t",
        transport=httpx.MockTransport(handler),
        sleep=(sleeps.append if sleeps is not None else lambda s: None),
        clock=lambda: 1000.0,
    )


def test_next_link():
    header = (
        '<https://api.github.com/x?page=2>; rel="next", '
        '<https://api.github.com/x?page=9>; rel="last"'
    )
    assert next_link(header) == "https://api.github.com/x?page=2"
    assert next_link('<https://api.github.com/x?page=1>; rel="prev"') is None
    assert next_link(None) is None


def test_iter_issues_follows_pages_and_skips_prs():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.params.get("page") == "2":
            return httpx.Response(200, json=[{"number": 1}])
        assert req.url.params["sort"] == "created"
        nxt = '<https://api.github.com/repos/o/r/issues?page=2>; rel="next"'
        return httpx.Response(
            200, json=[{"number": 3}, {"number": 2, "pull_request": {}}], headers={"link": nxt}
        )

    assert [i["number"] for i in gh_with(handler).iter_issues("o/r")] == [3, 1]


def test_waits_out_rate_limit_then_retries():
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        if len(calls) == 1:
            headers = {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1030"}
            return httpx.Response(403, headers=headers)
        return httpx.Response(200, json=[])

    sleeps: list[float] = []
    assert gh_with(handler, sleeps).timeline("o/r", 1) == []
    assert sleeps == [31.0]
    assert len(calls) == 2


def test_plain_403_is_not_retried():
    gh = gh_with(lambda req: httpx.Response(403, json={"message": "nope"}))
    with pytest.raises(httpx.HTTPStatusError):
        gh.timeline("o/r", 1)


def test_rate_limit_wait_prefers_retry_after():
    resp = httpx.Response(429, headers={"retry-after": "7"})
    assert rate_limit_wait(resp, now=0) == 7.0
    assert rate_limit_wait(httpx.Response(200), now=0) is None


def test_duplicate_of_via_graphql():
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST" and req.url.path == "/graphql"
        return httpx.Response(
            200, json={"data": {"repository": {"issue": {"duplicateOf": {"number": 42}}}}}
        )

    assert gh_with(handler).duplicate_of("o/r", 7) == 42


def test_duplicate_of_null():
    body = {"data": {"repository": {"issue": {"duplicateOf": None}}}}
    assert gh_with(lambda req: httpx.Response(200, json=body)).duplicate_of("o/r", 7) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Duplicate of #123", 123),
        ("closing, dupe of #9", 9),
        ("dup #77 thanks", 77),
        ("see #5 for context", None),
    ],
)
def test_duplicate_from_comments(text, expected):
    assert duplicate_from_comments([text]) == expected


def test_requires_token(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        GitHub()


def _mark(dup, canonical, at, marked=True):
    kind = "MarkedAsDuplicateEvent" if marked else "UnmarkedAsDuplicateEvent"
    return {
        "__typename": kind,
        "createdAt": at,
        "canonical": {"number": canonical},
        "duplicate": {"number": dup},
    }


def test_duplicate_marks_batches_issues_into_aliased_queries():
    queries = []

    def handler(req: httpx.Request) -> httpx.Response:
        query = json.loads(req.content)["query"]
        queries.append(query)
        repo = {}
        if "i1:issue" in query:
            repo["i1"] = {"timelineItems": {"nodes": [_mark(5, 1, "2020-01-01")]}}
            repo["i2"] = None  # transferred issue: null alias
        if "i3:issue" in query:
            # duplicate of a pull request: no Issue number on that side
            pr_mark = {**_mark(6, 3, "2020-01-02"), "canonical": {}}
            repo["i3"] = {"timelineItems": {"nodes": [pr_mark]}}
        return httpx.Response(200, json={"data": {"repository": repo}})

    marks = list(gh_with(handler).duplicate_marks("o/r", [1, 2, 3], batch=2))
    assert len(queries) == 2
    assert "i1:issue(number:1)" in queries[0] and "i2:issue(number:2)" in queries[0]
    assert marks == [DuplicateMark(5, 1, "2020-01-01", True)]


def test_duplicate_marks_raises_when_the_whole_query_fails():
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": None, "errors": [{"message": "bad"}]})

    with pytest.raises(RuntimeError, match="graphql error"):
        list(gh_with(handler).duplicate_marks("o/r", [1]))


def test_resolve_marks_replays_unmarks_and_repoints_in_time_order():
    marks = [
        DuplicateMark(10, 1, "2020-01-03", True),  # re-marked later against another issue
        DuplicateMark(10, 2, "2020-01-01", True),
        DuplicateMark(11, 3, "2020-01-01", True),
        DuplicateMark(11, 3, "2020-01-02", False),  # retracted
        DuplicateMark(12, 4, "2020-01-01", True),
        DuplicateMark(12, 4, "2020-01-01", True),  # same event seen on both timelines
    ]
    assert resolve_marks(marks) == {10: 1, 12: 4}


def test_maintainer_comment_names_the_original_but_reporters_and_negations_dont():
    def c(body, assoc="MEMBER"):
        return {"body": body, "author_association": assoc}

    assert duplicate_from_maintainer_comments([c("Duplicate of #12")]) == 12
    assert duplicate_from_maintainer_comments([c("dup of #12", assoc="NONE")]) is None
    assert duplicate_from_maintainer_comments([c("This is not a duplicate of #12")]) is None
    # a negated mention, then a real one in the same comment
    body = "Not a duplicate of #12. Closing as duplicate of #34."
    assert duplicate_from_maintainer_comments([c(body)]) == 34


def test_search_issues_reads_items_and_follows_pages():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.params.get("page") == "2":
            return httpx.Response(200, json={"items": [{"number": 2}]})
        assert req.url.params["q"] == "repo:o/r dup"
        nxt = '<https://api.github.com/search/issues?q=x&page=2>; rel="next"'
        return httpx.Response(200, json={"items": [{"number": 1}]}, headers={"link": nxt})

    assert [i["number"] for i in gh_with(handler).search_issues("repo:o/r dup")] == [1, 2]
