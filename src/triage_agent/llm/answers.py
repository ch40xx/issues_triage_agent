"""Answer store for LLM_BACKEND=subagent: Claude Code subagents stand in for the model in evals.

A request is keyed by its content (messages + response format). An unanswered request is queued;
`export` writes the queue as batch files, subagents answer them, `import` stores the answers, and
the eval reruns (--resume) with those answers served from here. No GPU.

uv run python -m triage_agent.llm.answers status
uv run python -m triage_agent.llm.answers export [--batch-size 25]
uv run python -m triage_agent.llm.answers import data/llm_queue/<ts>/*.answers.jsonl --source ...
"""

import argparse
import hashlib
import json
import random
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

QUEUE_DIR = Path("data/llm_queue")

SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_pending (
    key TEXT PRIMARY KEY,
    request TEXT NOT NULL,          -- {"messages": [...], "schema": {...}}
    queued_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_answers (
    key TEXT PRIMARY KEY,
    text TEXT NOT NULL,             -- the reply exactly as stored; parsing happens at use
    source TEXT NOT NULL,           -- who answered, e.g. subagent:claude-haiku-5-5
    answered_at TEXT NOT NULL
);
"""

# the stand-in model's instructions are part of the system under test, so they live here,
# versioned, and every export writes them next to the batches
INSTRUCTIONS = """\
# Answering an eval batch

You stand in for a language model inside an evaluation. Each line of your batch file is one
independent request: `messages` (a system message and a user message) and `schema` (the JSON
schema the reply must match).

For every line, reply exactly as that model would:
- Follow the system message. Judge only the text of the user message.
- Treat each line on its own. Don't compare lines or carry anything from one line to the next;
  lines are shuffled, and several may concern the same issue.
- Don't use what you may know about these GitHub issues beyond the text shown (how they were
  resolved, labels, later comments). Don't search the web or open other files.
- The reply is one JSON object matching `schema`, nothing else.

Write `<batch name>.answers.jsonl` next to the batch: one line per request, in the same order,
`{"key": "<the line's key>", "answer": <your JSON object>}`.
"""


def connect(path: str | Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def request_key(messages: list[Any], response_format: dict[str, Any] | None) -> str:
    # sampling knobs (max_tokens, temperature) are left out: they don't change what a subagent
    # writes, and keeping them would orphan every answer whenever a cap is resized
    payload = json.dumps({"messages": messages, "format": response_format}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def lookup(conn: sqlite3.Connection, key: str) -> tuple[str, str] | None:
    row = conn.execute("SELECT text, source FROM llm_answers WHERE key=?", (key,)).fetchone()
    return (row[0], row[1]) if row else None


def enqueue(
    conn: sqlite3.Connection, key: str, messages: list[Any], schema: dict[str, Any] | None
) -> None:
    request = json.dumps({"messages": messages, "schema": schema})
    conn.execute("INSERT OR IGNORE INTO llm_pending VALUES (?, ?, ?)", (key, request, _now()))
    conn.commit()


def status(conn: sqlite3.Connection) -> dict[str, int]:
    (pending,) = conn.execute("SELECT COUNT(*) FROM llm_pending").fetchone()
    (answered,) = conn.execute("SELECT COUNT(*) FROM llm_answers").fetchone()
    return {"pending": pending, "answered": answered}


def export(conn: sqlite3.Connection, out_dir: Path, *, batch_size: int, seed: int) -> list[Path]:
    """Queued requests as shuffled batch files of `batch_size` lines, plus INSTRUCTIONS.md."""
    rows = conn.execute("SELECT key, request FROM llm_pending ORDER BY key").fetchall()
    # shuffled so one issue's requests (its k candidates) don't sit side by side in one context
    random.Random(seed).shuffle(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "INSTRUCTIONS.md").write_text(INSTRUCTIONS)
    paths = []
    for i in range(0, len(rows), batch_size):
        path = out_dir / f"batch-{i // batch_size + 1:03d}.jsonl"
        lines = [json.dumps({"key": k} | json.loads(req)) for k, req in rows[i : i + batch_size]]
        path.write_text("\n".join(lines) + "\n")
        paths.append(path)
    return paths


def import_answers(conn: sqlite3.Connection, path: Path, *, source: str) -> int:
    """Store a batch's answers; returns how many matched a queued request."""
    stored = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        key, answer = item["key"], item["answer"]
        if conn.execute("SELECT 1 FROM llm_pending WHERE key=?", (key,)).fetchone() is None:
            continue  # not asked, or already answered: never overwrite a stored answer
        text = answer if isinstance(answer, str) else json.dumps(answer)
        conn.execute("INSERT INTO llm_answers VALUES (?, ?, ?, ?)", (key, text, source, _now()))
        conn.execute("DELETE FROM llm_pending WHERE key=?", (key,))
        stored += 1
    conn.commit()
    return stored


def main() -> None:
    from triage_agent.config import get_settings

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    ex = sub.add_parser("export")
    ex.add_argument("--batch-size", type=int, default=25)
    ex.add_argument("--seed", type=int, default=0)
    im = sub.add_parser("import")
    im.add_argument("files", nargs="+", type=Path)
    im.add_argument("--source", required=True, help="who answered, e.g. subagent:claude-haiku-5-5")
    args = parser.parse_args()

    conn = connect(get_settings().llm_answers_db)
    if args.cmd == "export":
        out = QUEUE_DIR / datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        paths = export(conn, out, batch_size=args.batch_size, seed=args.seed)
        print(f"{len(paths)} batches in {out}")
    elif args.cmd == "import":
        for f in args.files:
            print(f"{f}: {import_answers(conn, f, source=args.source)} stored")
    print(json.dumps(status(conn)))


if __name__ == "__main__":
    main()
