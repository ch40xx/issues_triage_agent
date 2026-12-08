"""SQLite issue store. Upserts everywhere so a re-run of the fetch is safe."""

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from triage_agent import rubric as rubric_mod

SCHEMA = """
CREATE TABLE IF NOT EXISTS issues (
    repo TEXT NOT NULL,
    number INTEGER NOT NULL,
    title TEXT NOT NULL,
    body TEXT,
    state TEXT NOT NULL,
    state_reason TEXT,
    created_at TEXT NOT NULL,
    closed_at TEXT,
    author TEXT,
    author_type TEXT,
    author_association TEXT,
    labels TEXT NOT NULL,           -- json list of label names at snapshot time
    issue_type TEXT,                -- github native type (Bug/Feature/Task) if set
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (repo, number)
);
-- who applied type info, from the timeline; needed for the "not the author" ground-truth rule
CREATE TABLE IF NOT EXISTS type_events (
    repo TEXT NOT NULL,
    number INTEGER NOT NULL,
    kind TEXT NOT NULL,             -- 'label' or 'issue_type'
    name TEXT,                      -- label name; null for issue_type (event doesn't carry it)
    actor TEXT,
    actor_type TEXT,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS type_events_issue ON type_events (repo, number);
CREATE TABLE IF NOT EXISTS timelines_fetched (
    repo TEXT NOT NULL,
    number INTEGER NOT NULL,
    PRIMARY KEY (repo, number)
);
CREATE TABLE IF NOT EXISTS duplicates (
    repo TEXT NOT NULL,
    number INTEGER NOT NULL,
    original INTEGER,               -- null when closed as duplicate but the original is unknown
    source TEXT NOT NULL,           -- 'graphql' | 'timeline' | 'comment' | 'none'
    PRIMARY KEY (repo, number)
);
-- every issue in the repo, for duplicate search. kept apart from `issues` so a bigger
-- search corpus can never change which issues are eligible for the label split
CREATE TABLE IF NOT EXISTS corpus (
    repo TEXT NOT NULL,
    number INTEGER NOT NULL,
    title TEXT NOT NULL,
    body TEXT,
    state TEXT NOT NULL,
    state_reason TEXT,
    created_at TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (repo, number)
);
-- one row per labeller and rubric version, so human audit labels and model labels can be
-- compared, and labels made under an old rubric never count toward the current one
CREATE TABLE IF NOT EXISTS missing_info_labels (
    repo TEXT NOT NULL,
    number INTEGER NOT NULL,
    source TEXT NOT NULL,           -- 'human' or the labelling model, e.g. 'claude-opus-5-5'
    rubric TEXT NOT NULL,           -- triage_agent.rubric.VERSION at labelling time
    missing INTEGER NOT NULL,       -- 1 = missing info per the rubric
    note TEXT,
    labeled_at TEXT NOT NULL,
    PRIMARY KEY (repo, number, source, rubric)
);
-- an explicit "can't judge this one", so a skip doesn't block the audit forever
CREATE TABLE IF NOT EXISTS label_skips (
    repo TEXT NOT NULL,
    number INTEGER NOT NULL,
    source TEXT NOT NULL,
    rubric TEXT NOT NULL,
    skipped_at TEXT NOT NULL,
    PRIMARY KEY (repo, number, source, rubric)
);
CREATE TABLE IF NOT EXISTS snapshots (
    repo TEXT PRIMARY KEY,
    taken_at TEXT NOT NULL,
    n_issues INTEGER NOT NULL
);
-- approved writes (M4). this table is the only place the agent "writes"; never github
CREATE TABLE IF NOT EXISTS actions (
    id INTEGER PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,  -- sha256(issue, action, payload): same write, one row
    repo TEXT NOT NULL,
    issue INTEGER,                          -- null for a run on pasted text
    action TEXT NOT NULL CHECK (action IN ('label', 'comment')),
    payload TEXT NOT NULL,
    run_id TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('agent', 'edited')),
    draft TEXT,                             -- the agent's proposal, if the reviewer edited it
    applied_at TEXT NOT NULL
);
-- served triage runs; their state lives in the checkpoint db under thread_id = run_id
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    repo TEXT NOT NULL,
    issue INTEGER,
    title TEXT NOT NULL,
    started_at TEXT NOT NULL
);
-- m5: drafted replies from one eval results file, scored per rubric criterion (ADR 0013)
CREATE TABLE IF NOT EXISTS draft_scores (
    run TEXT NOT NULL,                      -- results file stem, e.g. agent-holdout-<ts>
    number INTEGER NOT NULL,
    source TEXT NOT NULL,                   -- human, or the model that scored
    rubric TEXT NOT NULL,
    warranted INTEGER NOT NULL,
    accurate INTEGER NOT NULL,
    ask_adds_value INTEGER,                 -- null: the comment has no model sentence
    sendable INTEGER NOT NULL,
    note TEXT,
    PRIMARY KEY (run, number, source, rubric)
);
"""


@dataclass(frozen=True)
class Issue:
    repo: str
    number: int
    title: str
    body: str
    state: str
    state_reason: str | None
    created_at: str
    closed_at: str | None
    author: str | None
    author_type: str | None
    author_association: str | None
    labels: tuple[str, ...]
    issue_type: str | None


@dataclass(frozen=True)
class TypeEvent:
    kind: str
    name: str | None
    actor: str | None
    actor_type: str | None
    created_at: str | None


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def connect(path: str | Path, *, check_same_thread: bool = True) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    _migrate_labels(conn)
    conn.executescript(SCHEMA)
    return conn


def _migrate_labels(conn: sqlite3.Connection) -> None:
    """Older label tables lack `source` and/or `rubric`; every such row was made under rubric v1."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(missing_info_labels)")}
    if not cols or "rubric" in cols:
        return
    # before `source` existed, only humans labelled
    source = "source" if "source" in cols else "'human'"
    note = "note" if "note" in cols else "NULL"
    conn.execute("ALTER TABLE missing_info_labels RENAME TO missing_info_labels_old")
    conn.executescript(SCHEMA)
    conn.execute(
        f"INSERT INTO missing_info_labels SELECT repo, number, {source}, 'v1', missing, {note}, "
        "labeled_at FROM missing_info_labels_old"
    )
    conn.execute("DROP TABLE missing_info_labels_old")
    conn.commit()


def issue_from_api(repo: str, item: dict[str, Any]) -> Issue:
    user = item.get("user") or {}
    return Issue(
        repo=repo,
        number=item["number"],
        title=item["title"],
        body=item.get("body") or "",
        state=item["state"],
        state_reason=item.get("state_reason"),
        created_at=item["created_at"],
        closed_at=item.get("closed_at"),
        author=user.get("login"),
        author_type=user.get("type"),
        author_association=item.get("author_association"),
        labels=tuple(label["name"] for label in item.get("labels", [])),
        issue_type=(item.get("type") or {}).get("name"),
    )


def type_events_from_timeline(timeline: list[dict[str, Any]]) -> list[TypeEvent]:
    events = []
    for ev in timeline:
        kind = ev.get("event")
        if kind not in ("labeled", "issue_type_added", "issue_type_changed"):
            continue
        actor = ev.get("actor") or {}
        events.append(
            TypeEvent(
                kind="label" if kind == "labeled" else "issue_type",
                name=(ev.get("label") or {}).get("name") if kind == "labeled" else None,
                actor=actor.get("login"),
                actor_type=actor.get("type"),
                created_at=ev.get("created_at"),
            )
        )
    return events


def upsert_issue(conn: sqlite3.Connection, issue: Issue) -> None:
    conn.execute(
        """
        INSERT INTO issues VALUES
            (:repo, :number, :title, :body, :state, :state_reason, :created_at, :closed_at,
             :author, :author_type, :author_association, :labels, :issue_type, :fetched_at)
        ON CONFLICT (repo, number) DO UPDATE SET
            title=excluded.title, body=excluded.body, state=excluded.state,
            state_reason=excluded.state_reason, closed_at=excluded.closed_at,
            author_association=excluded.author_association, labels=excluded.labels,
            issue_type=excluded.issue_type, fetched_at=excluded.fetched_at
        """,
        {**issue.__dict__, "labels": json.dumps(list(issue.labels)), "fetched_at": now_iso()},
    )


def replace_type_events(
    conn: sqlite3.Connection, repo: str, number: int, events: list[TypeEvent]
) -> None:
    conn.execute("DELETE FROM type_events WHERE repo=? AND number=?", (repo, number))
    conn.executemany(
        "INSERT INTO type_events VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(repo, number, e.kind, e.name, e.actor, e.actor_type, e.created_at) for e in events],
    )
    conn.execute("INSERT OR IGNORE INTO timelines_fetched VALUES (?, ?)", (repo, number))


def has_timeline(conn: sqlite3.Connection, repo: str, number: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM timelines_fetched WHERE repo=? AND number=?", (repo, number)
    ).fetchone()
    return row is not None


def upsert_duplicate(
    conn: sqlite3.Connection, repo: str, number: int, original: int | None, source: str
) -> None:
    conn.execute(
        "INSERT INTO duplicates VALUES (?, ?, ?, ?) ON CONFLICT (repo, number) DO UPDATE SET "
        "original=excluded.original, source=excluded.source",
        (repo, number, original, source),
    )


def has_duplicate_row(conn: sqlite3.Connection, repo: str, number: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM duplicates WHERE repo=? AND number=?", (repo, number)
    ).fetchone()
    return row is not None


def record_snapshot(conn: sqlite3.Connection, repo: str, taken_at: str) -> None:
    n = conn.execute("SELECT COUNT(*) FROM issues WHERE repo=?", (repo,)).fetchone()[0]
    conn.execute(
        "INSERT INTO snapshots VALUES (?, ?, ?) ON CONFLICT (repo) DO UPDATE SET "
        "taken_at=excluded.taken_at, n_issues=excluded.n_issues",
        (repo, taken_at, n),
    )


def get_snapshot(conn: sqlite3.Connection, repo: str) -> str | None:
    row = conn.execute("SELECT taken_at FROM snapshots WHERE repo=?", (repo,)).fetchone()
    return row["taken_at"] if row else None


def _row_to_issue(row: sqlite3.Row) -> Issue:
    data = dict(row)
    data.pop("fetched_at")
    data["labels"] = tuple(json.loads(data["labels"]))
    return Issue(**data)


def get_issue(conn: sqlite3.Connection, repo: str, number: int) -> Issue | None:
    row = conn.execute("SELECT * FROM issues WHERE repo=? AND number=?", (repo, number)).fetchone()
    return _row_to_issue(row) if row else None


def all_issues(conn: sqlite3.Connection, repo: str) -> list[Issue]:
    rows = conn.execute(
        "SELECT * FROM issues WHERE repo=? ORDER BY created_at DESC, number DESC", (repo,)
    )
    return [_row_to_issue(r) for r in rows]


def type_events(conn: sqlite3.Connection, repo: str, number: int) -> list[TypeEvent]:
    rows = conn.execute(
        "SELECT kind, name, actor, actor_type, created_at FROM type_events "
        "WHERE repo=? AND number=?",
        (repo, number),
    )
    return [TypeEvent(**dict(r)) for r in rows]


HUMAN = "human"


def set_missing_info(
    conn: sqlite3.Connection,
    repo: str,
    number: int,
    missing: bool,
    *,
    source: str = HUMAN,
    rubric: str = rubric_mod.VERSION,
    note: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO missing_info_labels VALUES (?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (repo, number, source, rubric) DO UPDATE SET "
        "missing=excluded.missing, note=excluded.note, labeled_at=excluded.labeled_at",
        (repo, number, source, rubric, int(missing), note, now_iso()),
    )


def add_skip(
    conn: sqlite3.Connection,
    repo: str,
    number: int,
    *,
    source: str = HUMAN,
    rubric: str = rubric_mod.VERSION,
) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO label_skips VALUES (?, ?, ?, ?, ?)",
        (repo, number, source, rubric, now_iso()),
    )


def skipped(
    conn: sqlite3.Connection, repo: str, source: str = HUMAN, rubric: str = rubric_mod.VERSION
) -> set[int]:
    rows = conn.execute(
        "SELECT number FROM label_skips WHERE repo=? AND source=? AND rubric=?",
        (repo, source, rubric),
    )
    return {r["number"] for r in rows}


def labels_by_source(
    conn: sqlite3.Connection, repo: str, rubric: str = rubric_mod.VERSION
) -> dict[str, dict[int, bool]]:
    out: dict[str, dict[int, bool]] = {}
    rows = conn.execute(
        "SELECT number, source, missing FROM missing_info_labels WHERE repo=? AND rubric=?",
        (repo, rubric),
    )
    for r in rows:
        out.setdefault(r["source"], {})[r["number"]] = bool(r["missing"])
    return out


def missing_info_labels(
    conn: sqlite3.Connection, repo: str, rubric: str = rubric_mod.VERSION
) -> dict[int, tuple[bool, str]]:
    """Resolved ground truth: a human label wins over a model label for the same issue."""
    resolved: dict[int, tuple[bool, str]] = {}
    for source, labels in labels_by_source(conn, repo, rubric).items():
        for number, missing in labels.items():
            if number not in resolved or source == HUMAN:
                resolved[number] = (missing, source)
    return resolved


@dataclass(frozen=True)
class DupPair:
    duplicate: int
    original: int
    created_at: str  # when the duplicate was opened; decides its split
    source: str


def duplicate_pairs(conn: sqlite3.Connection, repo: str) -> list[DupPair]:
    """Closed duplicates whose original is in the corpus and was created earlier."""
    rows = conn.execute(
        """
        SELECT d.number, d.original, dup.created_at, d.source FROM duplicates d
        JOIN corpus dup ON dup.repo = d.repo AND dup.number = d.number
        JOIN corpus orig ON orig.repo = d.repo AND orig.number = d.original
        WHERE d.repo = ? AND dup.state = 'closed' AND orig.created_at < dup.created_at
        ORDER BY d.number
        """,
        (repo,),
    )
    return [DupPair(*r) for r in rows]


def unresolvable_duplicates(conn: sqlite3.Connection, repo: str) -> dict[str, int]:
    """Duplicate marks duplicate_pairs drops, by first reason: counted so the drop isn't silent."""
    rows = conn.execute(
        """
        SELECT CASE
            WHEN dup.number IS NULL THEN 'duplicate_not_in_corpus'
            WHEN orig.number IS NULL THEN 'original_not_in_corpus'
            WHEN dup.state != 'closed' THEN 'duplicate_still_open'
            WHEN orig.created_at >= dup.created_at THEN 'original_newer'
        END AS reason, COUNT(*) FROM duplicates d
        LEFT JOIN corpus dup ON dup.repo = d.repo AND dup.number = d.number
        LEFT JOIN corpus orig ON orig.repo = d.repo AND orig.number = d.original
        WHERE d.repo = ? GROUP BY reason
        """,
        (repo,),
    )
    return {reason: n for reason, n in rows if reason is not None}


def upsert_corpus_issue(conn: sqlite3.Connection, issue: Issue) -> None:
    conn.execute(
        """
        INSERT INTO corpus VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (repo, number) DO UPDATE SET
            title=excluded.title, body=excluded.body, state=excluded.state,
            state_reason=excluded.state_reason, fetched_at=excluded.fetched_at
        """,
        (
            issue.repo,
            issue.number,
            issue.title,
            issue.body,
            issue.state,
            issue.state_reason,
            issue.created_at,
            now_iso(),
        ),
    )


def corpus_numbers(conn: sqlite3.Connection, repo: str) -> list[int]:
    rows = conn.execute("SELECT number FROM corpus WHERE repo=? ORDER BY number", (repo,))
    return [r[0] for r in rows]


# graphql (native duplicateOf) beats a timeline mark, which beats a regex over comments
SOURCE_RANK = {"graphql": 0, "timeline": 1, "comment": 2, "none": 3}


def apply_duplicate_marks(
    conn: sqlite3.Connection, repo: str, marks: dict[int, int], source: str = "timeline"
) -> int:
    """Store pairs unless a stronger source already names an original for that issue."""
    written = 0
    for dup, original in marks.items():
        if SOURCE_RANK[source] < duplicate_source_rank(conn, repo, dup):
            upsert_duplicate(conn, repo, dup, original, source)
            written += 1
    return written


def duplicate_source_rank(conn: sqlite3.Connection, repo: str, number: int) -> int:
    """Rank of the source that currently names this issue's original; no row ranks weakest."""
    row = conn.execute(
        "SELECT source FROM duplicates WHERE repo=? AND number=?", (repo, number)
    ).fetchone()
    return SOURCE_RANK[row["source"]] if row else len(SOURCE_RANK)


@dataclass(frozen=True)
class ActionRow:
    idempotency_key: str
    repo: str
    issue: int | None
    action: str
    payload: str
    run_id: str
    source: str
    draft: str | None = None


def insert_action(conn: sqlite3.Connection, row: ActionRow) -> bool:
    """True if written; False if a row with that key already exists (the write already happened)."""
    cur = conn.execute(
        """INSERT OR IGNORE INTO actions
        (idempotency_key, repo, issue, action, payload, run_id, source, draft, applied_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            row.idempotency_key,
            row.repo,
            row.issue,
            row.action,
            row.payload,
            row.run_id,
            row.source,
            row.draft,
            now_iso(),
        ),
    )
    conn.commit()
    return cur.rowcount == 1


def actions_for_issue(conn: sqlite3.Connection, repo: str, issue: int | None) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM actions WHERE repo=? AND issue IS ? ORDER BY id", (repo, issue)
    ).fetchall()
    return [dict(r) for r in rows]


def add_run(
    conn: sqlite3.Connection, run_id: str, repo: str, issue: int | None, title: str
) -> None:
    conn.execute(
        "INSERT INTO runs (run_id, repo, issue, title, started_at) VALUES (?, ?, ?, ?, ?)",
        (run_id, repo, issue, title, now_iso()),
    )
    conn.commit()


def get_run(conn: sqlite3.Connection, run_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    return dict(row) if row else None


def all_runs(conn: sqlite3.Connection) -> list[dict]:
    # rowid breaks ties between runs started in the same second
    rows = conn.execute("SELECT * FROM runs ORDER BY started_at, rowid").fetchall()
    return [dict(r) for r in rows]
