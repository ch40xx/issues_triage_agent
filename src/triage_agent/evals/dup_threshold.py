"""Sweep the confirm threshold offline, from one agent run made with threshold 0.

Retrieval is deterministic and confirm runs at temperature 0, so "would this issue have been
confirmed at threshold t" is "its best score >= t and it was confirmed at 0". No new llm calls.

uv run python -m triage_agent.evals.dup_threshold evals/results/agent-dev-<ts>.json
Writes evals/results/dup-threshold-<split>-<ts>.json.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from triage_agent.config import get_settings
from triage_agent.data import store
from triage_agent.dups.index import DEFAULT_RECIPE
from triage_agent.dups.search import EmbeddingRetriever
from triage_agent.evals.meta import git_state
from triage_agent.evals.run_eval import duplicate_metrics
from triage_agent.graph.build import DUP_K

RESULTS_DIR = Path("evals/results")
THRESHOLDS = [round(0.50 + 0.025 * i, 3) for i in range(17)]  # 0.50 .. 0.90


def at_threshold(rows: list[dict], top: dict[int, float], t: float) -> list[dict]:
    """Rows as they'd be if the confirm call only ran when the best score reached t."""
    out = []
    for r in rows:
        if top[r["number"]] < t:
            r = {**r, "duplicate_of": None, "dup_status": "below_threshold"}
        out.append(r)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", help="an agent results file run with --dup-threshold 0")
    parser.add_argument("--db", default="data/triage.sqlite")
    args = parser.parse_args()

    doc = json.loads(Path(args.results).read_text())
    meta = doc["meta"]
    if meta.get("dup_threshold") != 0.0:
        parser.error("the sweep needs a run where every issue reached the confirm step")
    conn = store.connect(args.db)
    retriever = EmbeddingRetriever(conn, meta["repo"], DEFAULT_RECIPE, get_settings().embed_model)

    pair_rows = doc["duplicates"]["pair_predictions"]
    marked = {r["number"] for r in pair_rows}
    negatives = [r for r in doc["predictions"] if r["number"] not in marked]
    top: dict[int, float] = {}
    for r in pair_rows + negatives:
        title, body, created = conn.execute(
            "SELECT title, body, created_at FROM corpus WHERE repo=? AND number=?",
            (meta["repo"], r["number"]),
        ).fetchone()
        res = retriever.search(title, body or "", before=created, k=DUP_K, exclude=r["number"])
        top[r["number"]] = res.candidates[0].score if res.candidates else float("-inf")

    sweep = []
    for t in THRESHOLDS:
        m = duplicate_metrics(at_threshold(pair_rows, top, t), at_threshold(negatives, top, t))
        confirm_calls = sum(top[n] >= t for n in top)
        sweep.append(
            {
                "threshold": t,
                "confirm_call_rate": confirm_calls / len(top),
                **{
                    k: m[k]
                    for k in (
                        "recall",
                        "precision_on_pairs",
                        "false_duplicate_rate",
                        "precision_pooled",
                    )
                },
            }
        )
    out_doc = {
        "kind": "dup-threshold",
        "source_results": args.results,
        "split": meta["split"],
        "embed_recipe": DEFAULT_RECIPE,
        "git": git_state(),
        "sweep": sweep,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    out = RESULTS_DIR / f"dup-threshold-{meta['split']}-{ts}.json"
    out.write_text(json.dumps(out_doc, indent=1) + "\n")
    print(out)
    for s in sweep:
        print(
            f"t={s['threshold']:.3f} calls {s['confirm_call_rate']:.2f} recall {s['recall']:.2f} "
            f"false-dup {s['false_duplicate_rate']:.3f} prec(pairs) {s['precision_on_pairs']}"
        )


if __name__ == "__main__":
    main()
