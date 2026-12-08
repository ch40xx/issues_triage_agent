import httpx
import pytest

from triage_agent.data.github import (
    GitHub,
    duplicate_from_comments,
    next_link,
    rate_limit_wait,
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
