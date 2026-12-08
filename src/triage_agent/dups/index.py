"""Embedding and keyword (FTS5) indexes over the search corpus.

uv run python -m triage_agent.dups.index --recipe title+body1500
"""

import argparse
import hashlib
import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from triage_agent.config import get_settings
from triage_agent.data import store
from triage_agent.llm.client import EmbedResult, embed
from triage_agent.text import clean_body

log = logging.getLogger("triage_agent.index")

SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    repo TEXT NOT NULL,
    number INTEGER NOT NULL,
    model TEXT NOT NULL,
    recipe TEXT NOT NULL,           -- which text was embedded (see RECIPES)
    text_sha TEXT NOT NULL,         -- re-embed only when the text changes
    vector BLOB NOT NULL,           -- float32, unit length, so cosine = dot product
    PRIMARY KEY (repo, number, model, recipe)
);
-- repo/number are stored, not indexed: rowid can't carry the number once there are two repos
CREATE VIRTUAL TABLE IF NOT EXISTS corpus_fts
    USING fts5(repo UNINDEXED, number UNINDEXED, title, body);
"""

# nomic-embed-text is trained with task prefixes; without them retrieval quality drops
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

EmbedFn = Callable[..., EmbedResult]


@dataclass(frozen=True)
class Recipe:
    name: str
    body_chars: int  # 0 = title only


RECIPES = {
    r.name: r
    for r in (Recipe("title", 0), Recipe("title+body500", 500), Recipe("title+body1500", 1500))
}
# chosen with `make eval-retrieval` on dev pairs (ADR 0009)
DEFAULT_RECIPE = "title+body1500"


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def issue_text(title: str, body: str | None, recipe: Recipe) -> str:
    if recipe.body_chars == 0:
        return title
    return f"{title}\n\n{clean_body(body, max_chars=recipe.body_chars)}"


def unit(vec: list[float] | np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    return v / norm if norm else v


def build_embeddings(
    conn: sqlite3.Connection,
    repo: str,
    recipe: Recipe,
    *,
    model: str,
    embed_fn: EmbedFn = embed,
    batch: int = 64,
) -> dict[str, int]:
    ensure_schema(conn)
    existing = dict(
        conn.execute(
            "SELECT number, text_sha FROM embeddings WHERE repo=? AND model=? AND recipe=?",
            (repo, model, recipe.name),
        ).fetchall()
    )
    todo = []
    for number, title, body in conn.execute(
        "SELECT number, title, body FROM corpus WHERE repo=? ORDER BY number", (repo,)
    ):
        text = DOC_PREFIX + issue_text(title, body, recipe)
        sha = hashlib.sha256(text.encode()).hexdigest()[:16]
        if existing.get(number) != sha:
            todo.append((number, text, sha))

    n_corpus = conn.execute("SELECT COUNT(*) FROM corpus WHERE repo=?", (repo,)).fetchone()[0]
    tokens = 0
    for start in range(0, len(todo), batch):
        chunk = todo[start : start + batch]
        result = embed_fn([text for _, text, _ in chunk], model=model)
        tokens += result.usage.prompt_tokens
        conn.executemany(
            "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?, ?, ?)",
            [
                (repo, number, model, recipe.name, sha, unit(vec).tobytes())
                for (number, _, sha), vec in zip(chunk, result.vectors, strict=True)
            ],
        )
        conn.commit()
        log.info("embedded %s/%s", min(start + batch, len(todo)), len(todo))
    return {"embedded": len(todo), "unchanged": n_corpus - len(todo), "tokens": tokens}


def build_fts(conn: sqlite3.Connection, repo: str) -> int:
    """Rebuilt from scratch every time: a full rebuild over ~6k issues takes about a second."""
    ensure_schema(conn)
    conn.execute("DELETE FROM corpus_fts WHERE repo=?", (repo,))
    rows = conn.execute("SELECT number, title, body FROM corpus WHERE repo=?", (repo,)).fetchall()
    conn.executemany(
        "INSERT INTO corpus_fts (repo, number, title, body) VALUES (?, ?, ?, ?)",
        [(repo, number, title, clean_body(body)) for number, title, body in rows],
    )
    conn.commit()
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="pytest-dev/pytest")
    parser.add_argument("--db", default="data/triage.sqlite")
    parser.add_argument("--recipe", action="append", choices=sorted(RECIPES), help="repeatable")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("triage_agent.llm").setLevel(logging.WARNING)
    conn = store.connect(args.db)
    model = get_settings().embed_model
    for name in args.recipe or [DEFAULT_RECIPE]:
        log.info("%s: %s", name, build_embeddings(conn, args.repo, RECIPES[name], model=model))
    log.info("fts rows: %s", build_fts(conn, args.repo))


if __name__ == "__main__":
    main()
