"""Score the agent's drafted replies from one eval results file (ADR 0013).

Model scorer:  --export q.jsonl, score it elsewhere, --import scores.jsonl --source X
Human audit:   --audit (10 fixed drafts, scored blind: model scores are never shown)
Summary:       --summary (per-criterion rates per source, human/model agreement)
All modes take --results evals/results/agent-holdout-<ts>.json.
"""

import argparse
import json
import random
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

from triage_agent.data import store
from triage_agent.text import clean_body

VERSION = "v1"
CRITERIA = ("warranted", "accurate", "ask_adds_value", "sendable")
RUBRIC = f"""\
Draft rubric {VERSION}. Judge the whole comment as the reporter would receive it.
- warranted: this kind of comment is right for this issue: info it asks for is really missing,
  and a named original is really the same problem (y/n)
- accurate: nothing in it is false about the report, e.g. asking for something already given (y/n)
- ask_adds_value: the sentence after the template points at something specific in this report;
  '-' if the comment has no such sentence (y/n/-)
- sendable: a maintainer would post it without editing (y/n)"""
AUDIT_SIZE = 10
AUDIT_SEED = 0
# the original's text shown next to a duplicate draft: enough to judge "same problem"
ORIGINAL_CHARS = 1500


def run_name(results: Path) -> str:
    return results.stem


def drafts(doc: dict) -> list[dict]:
    return [r for r in doc["predictions"] if r.get("proposed_comment")]


def audit_sample(numbers: list[int], size: int = AUDIT_SIZE, seed: int = AUDIT_SEED) -> list[int]:
    ordered = sorted(numbers)
    return sorted(random.Random(seed).sample(ordered, min(size, len(ordered))))


def item(conn: sqlite3.Connection, repo: str, row: dict) -> dict[str, Any]:
    """What a scorer sees: the issue as opened, the comment, and the named original if any."""
    issue = store.get_issue(conn, repo, row["number"])
    if issue is None:
        raise LookupError(f"#{row['number']} not in the store")
    out = {
        "number": row["number"],
        "title": issue.title,
        "body": clean_body(issue.body, 4000),
        "comment": row["proposed_comment"],
        "has_ask": row.get("draft_status") == "with_ask",
    }
    if row.get("duplicate_of") is not None:
        out["original"] = original(conn, repo, row["duplicate_of"])
    return out


def original(conn: sqlite3.Connection, repo: str, number: int) -> dict[str, Any]:
    """Candidates come from the corpus (every earlier issue), not just the eval issues; a missing
    original would leave the scorer unable to judge the match (first m5 export hit this)."""
    found = conn.execute(
        "SELECT title, body FROM corpus WHERE repo = ? AND number = ?", (repo, number)
    ).fetchone()
    if found is None:
        issue = store.get_issue(conn, repo, number)
        found = (issue.title, issue.body) if issue else None
    if found is None:
        raise LookupError(f"named original #{number} is in neither the corpus nor the store")
    return {"number": number, "title": found[0], "body": clean_body(found[1], ORIGINAL_CHARS)}


def _bit(value: Any, criterion: str, number: int, nullable: bool) -> int | None:
    if value is None and nullable:
        return None
    if not isinstance(value, bool):
        raise ValueError(
            f"#{number}: {criterion} must be true/false" + (" or null" if nullable else "")
        )
    return int(value)


def save(
    conn: sqlite3.Connection, run: str, number: int, source: str, scores: dict, note: str | None
) -> None:
    vals = {c: _bit(scores.get(c), c, number, nullable=c == "ask_adds_value") for c in CRITERIA}
    conn.execute(
        "INSERT OR REPLACE INTO draft_scores (run, number, source, rubric, warranted, accurate,"
        " ask_adds_value, sendable, note) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (run, number, source, VERSION, *[vals[c] for c in CRITERIA], note),
    )


def import_scores(
    conn: sqlite3.Connection, run: str, path: Path, source: str, allowed: set[int]
) -> int:
    if source == store.HUMAN:
        raise ValueError("imported scores must name the model that made them")
    n = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["number"] not in allowed:
            raise ValueError(f"#{row['number']} has no draft in {run}")
        save(conn, run, row["number"], source, row, row.get("reason"))
        n += 1
    conn.commit()
    return n


def scores_by_source(conn: sqlite3.Connection, run: str) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    cur = conn.execute(
        "SELECT number, source, warranted, accurate, ask_adds_value, sendable FROM draft_scores"
        " WHERE run = ? AND rubric = ?",
        (run, VERSION),
    )
    for number, source, *vals in cur:
        out.setdefault(source, {})[number] = dict(zip(CRITERIA, vals, strict=True))
    return out


def summarize(by_source: dict[str, dict[int, dict]], n_drafts: int) -> dict[str, Any]:
    def rates(scores: dict[int, dict]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(scores)}
        for c in CRITERIA:
            vals = [s[c] for s in scores.values() if s[c] is not None]
            out[c] = {"rate": sum(vals) / len(vals) if vals else None, "n": len(vals)}
        return out

    human = by_source.get(store.HUMAN, {})
    agreement = {}
    for source, scores in by_source.items():
        if source == store.HUMAN:
            continue
        both = sorted(set(human) & set(scores))
        agreement[source] = {
            "n": len(both),
            **{
                c: sum(human[n][c] == scores[n][c] for n in both) / len(both) if both else None
                for c in CRITERIA
            },
        }
    return {
        "rubric": VERSION,
        "n_drafts": n_drafts,
        "by_source": {s: rates(v) for s, v in by_source.items()},
        "human_agreement": agreement,
    }


def score_loop(
    conn: sqlite3.Connection,
    run: str,
    items: list[dict],
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> int:
    done = 0
    for i, it in enumerate(items, 1):
        show(f"\n{'=' * 78}\n[{i}/{len(items)}] #{it['number']}: {it['title']}\n{'-' * 78}")
        show(it["body"] or "(empty body)")
        if orig := it.get("original"):
            show(f"{'-' * 78}\nNAMED ORIGINAL #{orig['number']}: {orig['title']}\n{orig['body']}")
        show(f"{'=' * 78}\nDRAFT COMMENT:\n{it['comment']}\n{'=' * 78}\n{RUBRIC}\n(q = quit)")
        scores: dict[str, bool | None] = {}
        for c in CRITERIA:
            options = {"y", "n", "q"} | ({"-"} if c == "ask_adds_value" else set())
            while (a := ask(f"{c}> ").strip().lower()) not in options:
                show(" / ".join(sorted(options)))
            if a == "q":
                return done
            scores[c] = None if a == "-" else a == "y"
        save(conn, run, it["number"], store.HUMAN, scores, None)
        conn.commit()
        done += 1
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--db", default="data/triage.sqlite")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", type=Path)
    mode.add_argument("--import", dest="import_path", type=Path)
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--summary", action="store_true")
    parser.add_argument("--source", help="scorer name for --import, e.g. claude-opus-5-5")
    args = parser.parse_args()

    doc = json.loads(args.results.read_text())
    repo, run = doc["meta"]["repo"], run_name(args.results)
    rows = drafts(doc)
    conn = store.connect(args.db)
    if args.export:
        with args.export.open("w") as f:
            for r in rows:
                f.write(json.dumps(item(conn, repo, r)) + "\n")
        print(f"exported {len(rows)} drafts to {args.export}\n\n{RUBRIC}")
    elif args.import_path:
        if not args.source:
            parser.error("--import needs --source")
        allowed = {r["number"] for r in rows}
        n = import_scores(conn, run, args.import_path, args.source, allowed)
        print(f"imported {n} scores from {args.source}")
    elif args.audit:
        done = set(scores_by_source(conn, run).get(store.HUMAN, {}))
        sample = set(audit_sample([r["number"] for r in rows]))
        todo = [item(conn, repo, r) for r in rows if r["number"] in sample - done]
        print(f"{len(todo)} drafts to score. Progress is saved after every draft.")
        print(f"\nscored {score_loop(conn, run, todo)} this session")
    else:
        print(json.dumps(summarize(scores_by_source(conn, run), len(rows)), indent=1))


if __name__ == "__main__":
    main()
