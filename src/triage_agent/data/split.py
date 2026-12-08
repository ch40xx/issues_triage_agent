"""Temporal split: newest eligible issues are the holdout, older ones the dev set (decision Q4).

uv run python -m triage_agent.data.split
"""

import argparse
import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from triage_agent.data import store
from triage_agent.data.labels import LabelMap, ground_truth, load_label_map

SPLITS_DIR = Path("evals/splits")
RESULTS_DIR = Path("evals/results")


@dataclass(frozen=True)
class Example:
    number: int
    label: str
    created_at: str


def eligible_examples(
    conn: sqlite3.Connection, repo: str, lm: LabelMap
) -> tuple[list[Example], Counter[str]]:
    """Eligible issues newest-first, plus a count of why the rest were excluded."""
    examples, reasons = [], Counter()
    for issue in store.all_issues(conn, repo):
        cls, reason = ground_truth(issue, store.type_events(conn, repo, issue.number), lm)
        reasons[reason] += 1
        if cls is not None:
            examples.append(Example(issue.number, cls, issue.created_at))
    return examples, reasons


def make_split(examples: list[Example], holdout_size: int) -> dict[str, list[Example]]:
    ordered = sorted(examples, key=lambda e: (e.created_at, e.number), reverse=True)
    return {"holdout": ordered[:holdout_size], "dev": ordered[holdout_size:]}


def split_path(repo: str) -> Path:
    return SPLITS_DIR / f"{repo.replace('/', '__')}.json"


def dup_split_path(repo: str) -> Path:
    return SPLITS_DIR / f"{repo.replace('/', '__')}.duplicates.json"


def split_pairs(pairs: list[store.DupPair], cutoff: str) -> dict[str, list[store.DupPair]]:
    """Same date cutoff as the label split: holdout duplicates are as recent as holdout labels."""
    return {
        "holdout": [p for p in pairs if p.created_at >= cutoff],
        "dev": [p for p in pairs if p.created_at < cutoff],
    }


def load_split(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="pytest-dev/pytest")
    parser.add_argument("--db", default="data/triage.sqlite")
    parser.add_argument("--holdout-size", type=int, default=100)
    args = parser.parse_args()

    lm = load_label_map()
    conn = store.connect(args.db)
    snapshot = store.get_snapshot(conn, args.repo)
    if snapshot is None:
        parser.error("no snapshot for this repo; run the fetch first")

    examples, reasons = eligible_examples(conn, args.repo, lm)
    split = make_split(examples, args.holdout_size)
    if len(split["holdout"]) < args.holdout_size:
        parser.error(f"only {len(examples)} eligible issues; fetch more")

    doc = {
        "repo": args.repo,
        "snapshot": snapshot,
        "label_map_sha256": lm.sha256,
        "holdout_size": args.holdout_size,
        **{
            name: [{"number": e.number, "label": e.label, "created_at": e.created_at} for e in rows]
            for name, rows in split.items()
        },
    }
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    split_path(args.repo).write_text(json.dumps(doc, indent=1) + "\n")

    cutoff = split["holdout"][-1].created_at
    pair_split = split_pairs(store.duplicate_pairs(conn, args.repo), cutoff)
    dup_doc = {
        "repo": args.repo,
        "holdout_cutoff": cutoff,
        **{name: [p.__dict__ for p in rows] for name, rows in pair_split.items()},
    }
    dup_split_path(args.repo).write_text(json.dumps(dup_doc, indent=1) + "\n")

    all_issues = store.all_issues(conn, args.repo)
    n_corpus = conn.execute("SELECT COUNT(*) FROM corpus WHERE repo=?", (args.repo,)).fetchone()[0]
    dup_rows = conn.execute(
        "SELECT source, COUNT(*) FROM duplicates WHERE repo=? GROUP BY source", (args.repo,)
    ).fetchall()
    stats = {
        "kind": "dataset",
        "repo": args.repo,
        "snapshot": snapshot,
        "label_map_sha256": lm.sha256,
        "issues_fetched": len(all_issues),
        "created_range": [all_issues[-1].created_at, all_issues[0].created_at],
        "exclusion_reasons": dict(reasons),
        "eligible": len(examples),
        "splits": {
            name: {
                "n": len(rows),
                "created_range": [rows[-1].created_at, rows[0].created_at] if rows else None,
                "classes": dict(Counter(e.label for e in rows)),
            }
            for name, rows in split.items()
        },
        "duplicate_rows_by_source": {source: n for source, n in dup_rows},
        "duplicate_pairs_resolvable": sum(len(rows) for rows in pair_split.values()),
        "duplicate_rows_unresolvable": store.unresolvable_duplicates(conn, args.repo),
        "search_corpus_issues": n_corpus,
        "duplicate_pairs": {
            "holdout_cutoff": cutoff,
            **{
                name: {"n": len(rows), "by_source": dict(Counter(p.source for p in rows))}
                for name, rows in pair_split.items()
            },
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"dataset-{args.repo.replace('/', '__')}.json"
    out.write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
