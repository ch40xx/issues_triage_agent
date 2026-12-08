"""Read-only GitHub client. GET for REST, GraphQL queries (POST, but read-only). Never writes."""

import os
import re
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx

API = "https://api.github.com"
_NEXT_LINK = re.compile(r'<([^>]+)>;\s*rel="next"')
# maintainers sometimes close as duplicate without the native link, only a comment
_DUP_COMMENT = re.compile(r"(?i)\bdup(?:e|licate)?(?:\s+of)?\s*:?\s+#(\d+)")
# "this is not a duplicate of #12" must not become a pair
_NEGATED = re.compile(r"(?i)\b(?:not|no|isn't|aren't|wasn't)\b[^.#\n]{0,25}$")
MAINTAINER_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
_MAX_ATTEMPTS = 5


def next_link(link_header: str | None) -> str | None:
    if not link_header:
        return None
    match = _NEXT_LINK.search(link_header)
    return match.group(1) if match else None


def rate_limit_wait(resp: httpx.Response, now: float) -> float | None:
    """Seconds to wait before retrying, or None if the response shouldn't be retried."""
    if resp.status_code in (403, 429):
        if "retry-after" in resp.headers:
            return float(resp.headers["retry-after"])
        if resp.headers.get("x-ratelimit-remaining") == "0":
            reset = float(resp.headers.get("x-ratelimit-reset", now + 60))
            return max(reset - now, 0) + 1
        # a 403 without rate-limit headers is a real permission error
        return None
    if resp.status_code >= 500:
        return 5.0
    return None


@dataclass(frozen=True)
class DuplicateMark:
    duplicate: int
    canonical: int
    created_at: str
    marked: bool  # False for an "unmarked as duplicate" event


def resolve_marks(marks: Iterable[DuplicateMark]) -> dict[int, int]:
    """duplicate -> original after replaying mark/unmark events in time order."""
    current: dict[int, int] = {}
    for m in sorted(set(marks), key=lambda m: (m.created_at, m.marked)):
        if m.marked:
            current[m.duplicate] = m.canonical  # a later mark re-points the duplicate
        elif current.get(m.duplicate) == m.canonical:
            del current[m.duplicate]
    return current


def duplicate_from_comments(comment_bodies: list[str]) -> int | None:
    for body in comment_bodies:
        match = _DUP_COMMENT.search(body or "")
        if match:
            return int(match.group(1))
    return None


def duplicate_from_maintainer_comments(comments: list[dict[str, Any]]) -> int | None:
    """First non-negated "duplicate of #N" by a maintainer; reporters' guesses don't count."""
    for c in comments:
        if c.get("author_association") not in MAINTAINER_ASSOCIATIONS:
            continue
        body = c.get("body") or ""
        for match in _DUP_COMMENT.finditer(body):
            if not _NEGATED.search(body[: match.start()]):
                return int(match.group(1))
    return None


class GitHub:
    def __init__(
        self,
        token: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        token = token or os.getenv("GITHUB_TOKEN")
        if not token:
            raise RuntimeError("GITHUB_TOKEN is not set; a read-only token goes in .env")
        self._http = httpx.Client(
            base_url=API,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=30,
            transport=transport,
        )
        self._sleep = sleep
        self._clock = clock
        self.requests_made = 0

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        for _ in range(_MAX_ATTEMPTS):
            resp = self._http.request(method, url, **kwargs)
            self.requests_made += 1
            wait = rate_limit_wait(resp, self._clock())
            if wait is None:
                resp.raise_for_status()
                return resp
            self._sleep(wait)
        resp.raise_for_status()
        return resp

    def _paginate(self, url: str, params: dict[str, Any] | None = None) -> Iterator[Any]:
        next_url: str | None = url
        while next_url:
            resp = self._request("GET", next_url, params=params)
            yield from resp.json()
            next_url = next_link(resp.headers.get("link"))
            # the next link already carries the query string
            params = None

    def iter_issues(self, repo: str, state: str = "all") -> Iterator[dict[str, Any]]:
        """Newest-created first. The issues endpoint also returns PRs; those are skipped."""
        params = {"state": state, "sort": "created", "direction": "desc", "per_page": 100}
        for item in self._paginate(f"/repos/{repo}/issues", params):
            if "pull_request" not in item:
                yield item

    def search_issues(self, query: str) -> Iterator[dict[str, Any]]:
        """Search API results (capped by GitHub at 1,000 per query)."""
        next_url: str | None = "/search/issues"
        params: dict[str, Any] | None = {"q": query, "per_page": 100}
        while next_url:
            resp = self._request("GET", next_url, params=params)
            yield from resp.json()["items"]
            next_url = next_link(resp.headers.get("link"))
            params = None

    def comments(self, repo: str, number: int) -> list[dict[str, Any]]:
        return list(self._paginate(f"/repos/{repo}/issues/{number}/comments", {"per_page": 100}))

    def timeline(self, repo: str, number: int) -> list[dict[str, Any]]:
        return list(self._paginate(f"/repos/{repo}/issues/{number}/timeline", {"per_page": 100}))

    def duplicate_of(self, repo: str, number: int) -> int | None:
        owner, name = repo.split("/")
        query = (
            "query($owner:String!,$name:String!,$number:Int!)"
            "{repository(owner:$owner,name:$name){issue(number:$number){duplicateOf{number}}}}"
        )
        variables = {"owner": owner, "name": name, "number": number}
        resp = self._request("POST", "/graphql", json={"query": query, "variables": variables})
        issue = ((resp.json().get("data") or {}).get("repository") or {}).get("issue") or {}
        dup = issue.get("duplicateOf")
        return dup["number"] if dup else None

    def duplicate_marks(
        self, repo: str, numbers: list[int], *, batch: int = 50
    ) -> Iterator[DuplicateMark]:
        """Mark/unmark-as-duplicate events on these issues' timelines, many issues per query.

        GitHub puts the event on the original's timeline, so scanning every issue finds every pair.
        """
        owner, name = repo.split("/")
        fields = "createdAt canonical{...on Issue{number}} duplicate{...on Issue{number}}"
        types = "MARKED_AS_DUPLICATE_EVENT,UNMARKED_AS_DUPLICATE_EVENT"
        for start in range(0, len(numbers), batch):
            # one alias per issue: i123:issue(number:123){...}
            aliases = " ".join(
                f"i{n}:issue(number:{n}){{timelineItems(itemTypes:[{types}],first:100)"
                f"{{nodes{{__typename ...on MarkedAsDuplicateEvent{{{fields}}} "
                f"...on UnmarkedAsDuplicateEvent{{{fields}}}}}}}}}"
                for n in numbers[start : start + batch]
            )
            query = (
                "query($owner:String!,$name:String!)"
                f"{{repository(owner:$owner,name:$name){{{aliases}}}}}"
            )
            variables = {"owner": owner, "name": name}
            body = self._request(
                "POST", "/graphql", json={"query": query, "variables": variables}
            ).json()
            repo_data = (body.get("data") or {}).get("repository")
            if repo_data is None:
                raise RuntimeError(f"graphql error: {body.get('errors')}")
            # an issue that was transferred or deleted comes back null with a partial error
            for issue in filter(None, repo_data.values()):
                for node in issue["timelineItems"]["nodes"]:
                    dup = (node.get("duplicate") or {}).get("number")
                    canonical = (node.get("canonical") or {}).get("number")
                    # a pull request on either side has no Issue number: not an issue pair
                    if dup and canonical:
                        yield DuplicateMark(
                            dup,
                            canonical,
                            node["createdAt"],
                            node["__typename"] == "MarkedAsDuplicateEvent",
                        )
