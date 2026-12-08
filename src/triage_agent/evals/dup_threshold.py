"""Sweep the confirm threshold offline, from one agent run made with threshold 0.

Retrieval is deterministic and confirm runs at temperature 0, so "would this issue have been
confirmed at threshold t" is "its best score >= t and it was confirmed at 0". No new llm calls,
and no new embedding calls: each row already stores its candidates' scores.

uv run python -m triage_agent.evals.dup_threshold evals/results/agent-dev-<ts>.json
Writes evals/results/dup-threshold-<split>-<ts>.json.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from triage_agent.evals.meta import git_state
from triage_agent.evals.run_eval import duplicate_metrics, row_candidates

RESULTS_DIR = Path("evals/results")
# dev top-1 cosines bunch between 0.80 and 0.90 for duplicates and non-duplicates alike, so a
# coarse grid from 0.5 spends most of its points where every issue still gets a confirm call
THRESHOLDS = [round(0.75 + 0.01 * i, 2) for i in range(18)]  # 0.75 .. 0.92
REPORTED = (
    "recall",
    "confirm_recall_when_retrieved",
    "proposal_rate_when_original_absent",
    "precision_on_pairs",
    "false_duplicate_rate",
    "precision_pooled",
)


def top_score(row: dict) -> float:
    return max((c["score"] for c in row_candidates(row)), default=float("-inf"))


def at_threshold(rows: list[dict], top: dict[int, float], t: float) -> list[dict]:
    """Rows as they'd be if the confirm call only ran when the best score reached t."""
    out = []
    for r in rows:
        if top[r["number"]] < t:
            r = {**r, "duplicate_of": None, "dup_status": "below_threshold"}
        out.append(r)
    return out


def sweep(pair_rows: list[dict], negatives: list[dict]) -> list[dict]:
    top = {r["number"]: top_score(r) for r in pair_rows + negatives}
    out = []
    for t in THRESHOLDS:
        m = duplicate_metrics(at_threshold(pair_rows, top, t), at_threshold(negatives, top, t))
        calls = sum(s >= t for s in top.values())
        out.append(
            {"threshold": t, "confirm_call_rate": calls / len(top)} | {k: m[k] for k in REPORTED}
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", help="an agent results file run with --dup-threshold 0")
    args = parser.parse_args()

    doc = json.loads(Path(args.results).read_text())
    meta = doc["meta"]
    if meta.get("dup_threshold") != 0.0:
        parser.error("the sweep needs a run where every issue reached the confirm step")
    pair_rows = doc["duplicates"]["pair_predictions"]
    marked = {r["number"] for r in pair_rows}
    negatives = [r for r in doc["predictions"] if r["number"] not in marked]
    if any("score" not in c for r in pair_rows + negatives for c in row_candidates(r)):
        parser.error("rows lack candidate scores (results file older than M3 iteration 2)")
    rows = sweep(pair_rows, negatives)

    out_doc = {
        "kind": "dup-threshold",
        "source_results": args.results,
        # the source run's own provenance, so the sweep stays traceable to the code that made it
        "source_git": meta.get("git"),
        "source_prompt_sha256": meta.get("prompt_sha256"),
        "split": meta["split"],
        "embed_recipe": meta.get("embed_recipe"),
        "git": git_state(),
        "sweep": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    out = RESULTS_DIR / f"dup-threshold-{meta['split']}-{ts}.json"
    out.write_text(json.dumps(out_doc, indent=1) + "\n")
    print(out)
    for s in rows:
        print(
            f"t={s['threshold']:.2f} calls {s['confirm_call_rate']:.2f} recall {s['recall']:.3f} "
            f"absent-claims {s['proposal_rate_when_original_absent']} "
            f"false-dup {s['false_duplicate_rate']:.3f} prec(pairs) {s['precision_on_pairs']}"
        )


if __name__ == "__main__":
    main()
