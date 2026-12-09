"""Top-k earlier issues for a new one. Two retrievers behind one interface: embeddings and BM25."""

import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from triage_agent.dups.index import (
    QUERY_PREFIX,
    RECIPES,
    EmbedFn,
    Recipe,
    ensure_schema,
    issue_text,
    unit,
)
from triage_agent.llm.client import embed
from triage_agent.text import clean_body


@dataclass(frozen=True)
class Candidate:
    number: int
    title: str
    body: str
    created_at: str
    score: float


@dataclass(frozen=True)
class SearchResult:
    candidates: list[Candidate]
    # an embedding retriever spends tokens on the query; keyword search spends none
    usage: dict[str, Any] | None = field(default=None)


class Retriever(Protocol):
    name: str

    def search(
        self, title: str, body: str, *, before: str, k: int, exclude: int | None = None
    ) -> SearchResult: ...


class EmbeddingRetriever:
    """Brute-force cosine over the whole corpus held in memory (~6.5k x 768 floats ≈ 20 MB)."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        repo: str,
        recipe: Recipe | str,
        model: str,
        *,
        embed_fn: EmbedFn = embed,
        query_prefix: str = QUERY_PREFIX,
    ) -> None:
        self.recipe = RECIPES[recipe] if isinstance(recipe, str) else recipe
        self.model = model
        self.name = f"embed:{self.recipe.name}:{query_prefix.strip(': ')}"
        self._embed = embed_fn
        self._prefix = query_prefix
        ensure_schema(conn)
        rows = conn.execute(
            """
            SELECT e.number, e.vector, c.title, c.body, c.created_at FROM embeddings e
            JOIN corpus c ON c.repo = e.repo AND c.number = e.number
            WHERE e.repo = ? AND e.model = ? AND e.recipe = ? ORDER BY e.number
            """,
            (repo, model, self.recipe.name),
        ).fetchall()
        if not rows:
            raise RuntimeError(f"no {model}/{self.recipe.name} embeddings; run `make index`")
        self._numbers = np.array([r[0] for r in rows])
        self._matrix = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        # iso-8601 utc strings sort like the times they name, so `<` on them is a time filter
        self._created = np.array([r[4] for r in rows])
        self._docs = {r[0]: (r[2], r[3] or "", r[4]) for r in rows}

    def search(
        self, title: str, body: str, *, before: str, k: int, exclude: int | None = None
    ) -> SearchResult:
        result = self._embed(
            [self._prefix + issue_text(title, body, self.recipe)], model=self.model
        )
        candidates = self._rank(unit(result.vectors[0]), before=before, k=k, exclude=exclude)
        return SearchResult(candidates, {"node": "find_duplicates", **result.usage.model_dump()})

    def similar_to(self, number: int, *, before: str, k: int) -> SearchResult:
        """Neighbours of an indexed issue by its stored vector: no embedding call, no gpu.

        The stored vector carries the document prefix, not the query one, so the ranking can
        differ a little from what `search` gives the agent for the same issue (ADR 0014).
        """
        hits = np.flatnonzero(self._numbers == number)
        if hits.size == 0:
            raise KeyError(number)
        return SearchResult(self._rank(self._matrix[hits[0]], before=before, k=k, exclude=number))

    def _rank(
        self, vec: np.ndarray, *, before: str, k: int, exclude: int | None
    ) -> list[Candidate]:
        scores = self._matrix @ vec
        allowed = self._created < before
        if exclude is not None:
            allowed &= self._numbers != exclude
        scores = np.where(allowed, scores, -np.inf)
        k = min(k, int(allowed.sum()))
        top = np.argsort(-scores, kind="stable")[:k]
        candidates = []
        for i in top:
            number = int(self._numbers[i])
            t, b, created = self._docs[number]
            candidates.append(Candidate(number, t, b, created, float(scores[i])))
        return candidates


_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
# only words common enough to waste query slots; BM25's idf already discounts the rest
_STOP = frozenset(
    "the and for with this that when from not are was but have has you your can its".split()
)
MAX_QUERY_TERMS = 64


def fts_query(text: str) -> str:
    """OR of quoted distinct words in order of appearance, so the title's words come first."""
    words = dict.fromkeys(w.lower() for w in _WORD.findall(text))
    terms = [w for w in words if w not in _STOP][:MAX_QUERY_TERMS]
    # quoting makes every term a literal: no FTS5 syntax can leak in from issue text
    return " OR ".join(f'"{w}"' for w in terms)


class BM25Retriever:
    """SQLite FTS5 keyword search: what a maintainer's own search box roughly does."""

    name = "bm25"

    def __init__(self, conn: sqlite3.Connection, repo: str) -> None:
        ensure_schema(conn)
        self._conn = conn
        self._repo = repo

    def search(
        self, title: str, body: str, *, before: str, k: int, exclude: int | None = None
    ) -> SearchResult:
        query = fts_query(f"{title}\n{clean_body(body)}")
        if not query:
            return SearchResult([])
        rows = self._conn.execute(
            """
            SELECT c.number, c.title, c.body, c.created_at,
                   bm25(corpus_fts, 0, 0, 2.0, 1.0) AS rank  -- title words count double
            FROM corpus_fts JOIN corpus c
                ON c.repo = corpus_fts.repo AND c.number = corpus_fts.number
            WHERE corpus_fts MATCH ? AND corpus_fts.repo = ?
                AND c.created_at < ? AND c.number != ?
            ORDER BY rank LIMIT ?
            """,
            (query, self._repo, before, -1 if exclude is None else exclude, k),
        ).fetchall()
        # fts5's bm25() is "lower is better"; flip it so every retriever ranks high-to-low
        return SearchResult([Candidate(r[0], r[1], r[2] or "", r[3], -r[4]) for r in rows])
