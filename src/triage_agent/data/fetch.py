"""Fetch issues newest-first until enough eligible ones exist (decision Q16).

uv run python -m triage_agent.data.fetch --repo pytest-dev/pytest
"""

import argparse
import logging
import sqlite3

from triage_agent.data import store
from triage_agent.data.github import GitHub, duplicate_from_comments
from triage_agent.data.labels import LabelMap, ground_truth, load_label_map, needs_timeline

log = logging.getLogger("triage_agent.fetch")


def fetch(
    gh: GitHub,
    conn: sqlite3.Connection,
    repo: str,
    lm: LabelMap,
    *,
    target_eligible: int,
    max_issues: int,
) -> dict[str, int]:
    taken_at = store.now_iso()
    stats = {"issues": 0, "eligible": 0, "timelines": 0, "duplicates": 0}

    for item in gh.iter_issues(repo):
        issue = store.issue_from_api(repo, item)
        store.upsert_issue(conn, issue)
        stats["issues"] += 1

        timeline: list[dict] | None = None
        is_dup = issue.state_reason == "duplicate"
        wants_timeline = needs_timeline(issue, lm) or is_dup
        if wants_timeline and not store.has_timeline(conn, repo, issue.number):
            timeline = gh.timeline(repo, issue.number)
            store.replace_type_events(
                conn, repo, issue.number, store.type_events_from_timeline(timeline)
            )
            stats["timelines"] += 1

        if is_dup and not store.has_duplicate_row(conn, repo, issue.number):
            original, source = gh.duplicate_of(repo, issue.number), "graphql"
            if original is None:
                if timeline is None:
                    timeline = gh.timeline(repo, issue.number)
                comments = [e.get("body", "") for e in timeline if e.get("event") == "commented"]
                original = duplicate_from_comments(comments)
                source = "comment" if original is not None else "none"
            store.upsert_duplicate(conn, repo, issue.number, original, source)
            stats["duplicates"] += 1

        cls, _ = ground_truth(issue, store.type_events(conn, repo, issue.number), lm)
        if cls is not None:
            stats["eligible"] += 1
        conn.commit()

        if stats["issues"] % 100 == 0:
            log.info("fetched %s issues, %s eligible", stats["issues"], stats["eligible"])
        if stats["eligible"] >= target_eligible or stats["issues"] >= max_issues:
            break

    store.record_snapshot(conn, repo, taken_at)
    conn.commit()
    stats["requests"] = gh.requests_made
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="pytest-dev/pytest")
    parser.add_argument("--db", default="data/triage.sqlite")
    parser.add_argument("--target-eligible", type=int, default=260)
    parser.add_argument("--max-issues", type=int, default=2000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    lm = load_label_map()
    if lm.repo != args.repo:
        parser.error(f"label map is for {lm.repo}, not {args.repo}")

    stats = fetch(
        GitHub(),
        store.connect(args.db),
        args.repo,
        lm,
        target_eligible=args.target_eligible,
        max_issues=args.max_issues,
    )
    log.info("done: %s", stats)


if __name__ == "__main__":
    main()
