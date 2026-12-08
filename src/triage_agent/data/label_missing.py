"""Hand-label missing-info on bugs (decision Q17). Never shows model output, so labels stay blind.

uv run python -m triage_agent.data.label_missing
"""

import argparse
import sqlite3
from collections.abc import Callable

from triage_agent.data import store
from triage_agent.data.split import load_split, split_path
from triage_agent.text import clean_body

RUBRIC = """\
Missing info = the bug report lacks ANY of:
  1. a runnable reproduction (code snippet or commands)
  2. the observed behaviour (traceback, error output, or what went wrong)
  3. pytest and Python versions
Answer: y = missing info, n = complete, s = skip, q = quit"""


def queue(split_doc: dict, labeled: dict[int, bool], dev_quota: int) -> list[int]:
    """All holdout bugs first (they gate the holdout run), then up to dev_quota dev bugs."""
    holdout = [e["number"] for e in split_doc["holdout"] if e["label"] == "bug"]
    dev = [e["number"] for e in split_doc["dev"] if e["label"] == "bug"][:dev_quota]
    return [n for n in holdout + dev if n not in labeled]


def label_loop(
    conn: sqlite3.Connection,
    repo: str,
    numbers: list[int],
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> int:
    done = 0
    for i, number in enumerate(numbers, 1):
        issue = store.get_issue(conn, repo, number)
        if issue is None:
            continue
        show(f"\n{'=' * 78}\n[{i}/{len(numbers)}] #{number}: {issue.title}\n{'-' * 78}")
        show(clean_body(issue.body, max_chars=4000) or "(empty body)")
        show(f"{'-' * 78}\n{RUBRIC}")
        while (answer := ask("> ").strip().lower()) not in {"y", "n", "s", "q"}:
            show("y / n / s / q")
        if answer == "q":
            break
        if answer in {"y", "n"}:
            store.set_missing_info(conn, repo, number, answer == "y")
            conn.commit()
            done += 1
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="pytest-dev/pytest")
    parser.add_argument("--db", default="data/triage.sqlite")
    parser.add_argument("--dev-quota", type=int, default=30)
    args = parser.parse_args()

    conn = store.connect(args.db)
    todo = queue(
        load_split(split_path(args.repo)),
        store.missing_info_labels(conn, args.repo),
        args.dev_quota,
    )
    print(f"{len(todo)} bugs to label. Progress is saved after every answer.")
    done = label_loop(conn, args.repo, todo)
    print(f"\nlabeled {done} this session")


if __name__ == "__main__":
    main()
