"""Retrieval-only eval: does the original show up in the top k? No LLM involved.

uv run python -m triage_agent.evals.retrieval --split dev
Writes evals/results/retrieval-<split>-<ts>.json.
"""

import argparse
import json
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from triage_agent.config import get_settings
from triage_agent.data import store
from triage_agent.data.split import dup_split_path
from triage_agent.dups.index import DOC_PREFIX, QUERY_PREFIX, RECIPES
from triage_agent.dups.search import BM25Retriever, EmbeddingRetriever, Retriever
from triage_agent.evals import metrics
from triage_agent.evals.meta import git_state, model_digest

RESULTS_DIR = Path("evals/results")
DEPTH = 50  # ranks past this count as "not retrieved"


def mentions_original(title: str, body: str, original: int) -> bool:
    """Bodies are current, not as-opened: a later "dup of #N" edit would leak the answer."""
    return re.search(rf"#{original}\b|/issues/{original}\b", f"{title}\n{body}") is not None


def eval_pairs(conn: sqlite3.Connection, repo: str, split: str) -> tuple[list[dict], int]:
    """The split's pairs with the duplicate's text; leaky pairs are dropped and counted."""
    doc = json.loads(dup_split_path(repo).read_text())
    kept, leaky = [], 0
    for pair in doc[split]:
        row = conn.execute(
            "SELECT title, body FROM corpus WHERE repo=? AND number=?", (repo, pair["duplicate"])
        ).fetchone()
        title, body = row[0], row[1] or ""
        if mentions_original(title, body, pair["original"]):
            leaky += 1
            continue
        kept.append({**pair, "title": title, "body": body})
    return kept, leaky


def rank_of(retriever: Retriever, pair: dict) -> tuple[int | None, dict | None]:
    res = retriever.search(
        pair["title"], pair["body"], before=pair["created_at"], k=DEPTH, exclude=pair["duplicate"]
    )
    numbers = [c.number for c in res.candidates]
    rank = numbers.index(pair["original"]) + 1 if pair["original"] in numbers else None
    return rank, res.usage


def evaluate(retriever: Retriever, pairs: list[dict]) -> dict[str, Any]:
    ranked = [(p, *rank_of(retriever, p)) for p in pairs]
    ranks = [r for _, r, _ in ranked]
    latencies = [u["latency_ms"] for _, _, u in ranked if u]
    out: dict[str, Any] = metrics.rank_metrics(ranks)
    out["hit@3_ci95"] = metrics.bootstrap_ci(ranks, lambda s: metrics.rank_metrics(s)["hit@3"])
    out["mrr_ci95"] = metrics.bootstrap_ci(ranks, lambda s: metrics.rank_metrics(s)["mrr"])
    out["query_tokens"] = sum(u["prompt_tokens"] for _, _, u in ranked if u)
    if latencies:
        out["query_latency_ms_p50"] = metrics.percentile(latencies, 50)
    out["ranks"] = {p["duplicate"]: r for p, r, _ in ranked}
    return out


def paired_hit_diff(
    ranks: dict[int, int | None], base: dict[int, int | None], k: int = 3
) -> tuple[float, float]:
    """Same queries for both systems, so resample queries, not systems: a paired interval."""
    hit = {n: r is not None and r <= k for n, r in ranks.items()}
    base_hit = {n: r is not None and r <= k for n, r in base.items()}
    diffs = [float(hit[n]) - float(base_hit[n]) for n in hit]
    return metrics.bootstrap_ci(diffs, lambda s: sum(s) / len(s))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="pytest-dev/pytest")
    parser.add_argument("--db", default="data/triage.sqlite")
    parser.add_argument("--split", default="dev", choices=["dev", "holdout"])
    parser.add_argument("--recipe", action="append", choices=sorted(RECIPES), help="repeatable")
    args = parser.parse_args()

    conn = store.connect(args.db)
    model = get_settings().embed_model
    pairs, leaky = eval_pairs(conn, args.repo, args.split)
    retrievers: list[Retriever] = [BM25Retriever(conn, args.repo)]
    for name in args.recipe or sorted(RECIPES):
        # asymmetric (query vs document prefix) and symmetric (both "document") variants
        for prefix in (QUERY_PREFIX, DOC_PREFIX):
            retrievers.append(EmbeddingRetriever(conn, args.repo, name, model, query_prefix=prefix))

    results = {r.name: evaluate(r, pairs) for r in retrievers}
    for name, res in results.items():
        if name != "bm25":
            res["hit@3_minus_bm25_ci95"] = paired_hit_diff(res["ranks"], results["bm25"]["ranks"])
    doc = {
        "kind": "retrieval",
        "split": args.split,
        "repo": args.repo,
        "n_pairs": len(pairs),
        "excluded_body_mentions_original": leaky,
        "depth": DEPTH,
        "embed_model": model,
        "embed_model_digest": model_digest(model),
        "bm25": {"weights": {"title": 2.0, "body": 1.0}},
        "configs_tried": len(retrievers),
        "git": git_state(),
        "results": results,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    out = RESULTS_DIR / f"retrieval-{args.split}-{ts}.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(out)
    for name, r in results.items():
        print(
            f"{name:40s} hit@1 {r['hit@1']:.2f}  hit@3 {r['hit@3']:.2f} "
            f"{tuple(round(x, 2) for x in r['hit@3_ci95'])}  hit@10 {r['hit@10']:.2f}  "
            f"mrr {r['mrr']:.2f}  vs bm25 {r.get('hit@3_minus_bm25_ci95', '')}"
        )


if __name__ == "__main__":
    main()
