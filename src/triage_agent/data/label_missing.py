"""Missing-info labels on bugs (decisions Q13, Q17). Never shows model predictions.

Human, full queue:     uv run python -m triage_agent.data.label_missing
Human, audit sample:   uv run python -m triage_agent.data.label_missing --audit
Model labelling:       --export q.jsonl, label it elsewhere, --import labels.jsonl --source X
"""

import argparse
import json
import random
import sqlite3
from collections.abc import Callable
from pathlib import Path

from triage_agent import rubric
from triage_agent.data import store
from triage_agent.data.split import load_split, split_path
from triage_agent.text import clean_body

RUBRIC = f"""\
Missing info (rubric {rubric.VERSION}) = the bug report lacks ANY of:
{rubric.CRITERIA}
Answer: y = missing info, n = complete, s = can't judge (skip), q = quit"""
AUDIT_SIZE = 20
AUDIT_SEED = 0


def queue(split_doc: dict, labeled: set[int] | dict, dev_quota: int) -> list[int]:
    """All holdout bugs first (they gate the holdout run), then up to dev_quota dev bugs."""
    holdout = [e["number"] for e in split_doc["holdout"] if e["label"] == "bug"]
    dev = [e["number"] for e in split_doc["dev"] if e["label"] == "bug"][:dev_quota]
    return [n for n in holdout + dev if n not in labeled]


def audit_sample(split_doc: dict, size: int = AUDIT_SIZE, seed: int = AUDIT_SEED) -> list[int]:
    """Fixed random holdout bugs a human labels blind, to measure model-label agreement."""
    bugs = sorted(e["number"] for e in split_doc["holdout"] if e["label"] == "bug")
    return sorted(random.Random(seed).sample(bugs, min(size, len(bugs))))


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
        if answer == "s":
            store.add_skip(conn, repo, number)
            conn.commit()
        if answer in {"y", "n"}:
            store.set_missing_info(conn, repo, number, answer == "y", source=store.HUMAN)
            conn.commit()
            done += 1
    return done


def export_queue(conn: sqlite3.Connection, repo: str, numbers: list[int], path: Path) -> int:
    """Only title + cleaned body leave the store: the same view a human labeller gets."""
    with path.open("w") as f:
        for number in numbers:
            issue = store.get_issue(conn, repo, number)
            if issue is None:
                continue
            row = {"number": number, "title": issue.title, "body": clean_body(issue.body, 4000)}
            f.write(json.dumps(row) + "\n")
    return len(numbers)


def import_labels(
    conn: sqlite3.Connection, repo: str, path: Path, source: str, allowed: set[int]
) -> int:
    if source == store.HUMAN:
        raise ValueError("imported labels must name the model that made them")
    n = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["number"] not in allowed:
            raise ValueError(f"#{row['number']} is not in the labelling queue")
        if not isinstance(row["missing"], bool):
            raise ValueError(f"#{row['number']}: 'missing' must be true/false")
        store.set_missing_info(
            conn,
            repo,
            row["number"],
            row["missing"],
            source=source,
            rubric=row.get("rubric", rubric.VERSION),
            note=row.get("reason"),
        )
        n += 1
    conn.commit()
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="pytest-dev/pytest")
    parser.add_argument("--db", default="data/triage.sqlite")
    parser.add_argument("--dev-quota", type=int, default=30)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true", help="human-label the fixed audit sample")
    mode.add_argument("--export", type=Path, help="write the queue as jsonl for a model labeller")
    mode.add_argument("--import", dest="import_path", type=Path, help="read model labels (jsonl)")
    parser.add_argument("--source", help="labeller name for --import, e.g. claude-opus-5-5")
    args = parser.parse_args()

    conn = store.connect(args.db)
    split_doc = load_split(split_path(args.repo))
    by_source = store.labels_by_source(conn, args.repo)
    full_queue = queue(split_doc, set(), args.dev_quota)

    if args.export:
        done = set(by_source.get(args.source, {})) if args.source else set()
        todo = [n for n in full_queue if n not in done]
        print(
            f"exported {export_queue(conn, args.repo, todo, args.export)} issues to {args.export}"
        )
        return
    if args.import_path:
        if not args.source:
            parser.error("--import needs --source")
        n = import_labels(conn, args.repo, args.import_path, args.source, set(full_queue))
        print(f"imported {n} labels from {args.source}")
        return

    handled = set(by_source.get(store.HUMAN, {})) | store.skipped(conn, args.repo)
    pool = audit_sample(split_doc) if args.audit else full_queue
    todo = [n for n in pool if n not in handled]
    print(f"{len(todo)} bugs to label. Progress is saved after every answer.")
    done = label_loop(conn, args.repo, todo)
    print(f"\nlabeled {done} this session")


if __name__ == "__main__":
    main()
