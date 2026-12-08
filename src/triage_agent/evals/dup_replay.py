"""Replay one pairwise-judge run offline: how many candidates to judge (k), and which rule counts.

Each candidate is judged in its own call (ADR 0009), so judging only the first k of them is the
same run with the later calls dropped, and a stricter rule is a filter on the stored judgements.
No new llm calls.

uv run python -m triage_agent.evals.dup_replay evals/results/agent-dev-<ts>.json
Writes evals/results/dup-replay-<split>-<ts>.json.
"""

import argparse
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from triage_agent.evals.meta import git_state
from triage_agent.evals.run_eval import duplicate_metrics

RESULTS_DIR = Path("evals/results")


def _same(c: dict) -> bool:
    return c.get("verdict") == "same"


RULES: dict[str, Callable[[dict], bool]] = {
    "same": _same,
    "same+detail": lambda c: _same(c) and bool((c.get("shared_detail") or "").strip()),
    "same+in_new": lambda c: _same(c) and bool(c.get("detail_in_new")),
    "same+in_both": lambda c: (
        _same(c) and bool(c.get("detail_in_new")) and bool(c.get("detail_in_candidate"))
    ),
}
REPORTED = (
    "retrieved_in_candidates",
    "recall",
    "confirm_recall_when_retrieved",
    "proposal_rate_when_original_absent",
    "precision_on_pairs",
    "false_duplicate_rate",
)


def replay(rows: list[dict], k: int, rule: str) -> list[dict]:
    """Rows as if only the first k candidates had been judged and `rule` picked the duplicate."""
    out = []
    for r in rows:
        cands = r["dup_candidates"][:k]
        hit = [c for c in cands if RULES[rule](c)]
        out.append(
            {**r, "dup_candidates": cands, "duplicate_of": hit[0]["number"] if hit else None}
        )
    return out


def grid(pair_rows: list[dict], negatives: list[dict], k_max: int) -> list[dict]:
    out = []
    for rule in RULES:
        for k in range(1, k_max + 1):
            m = duplicate_metrics(replay(pair_rows, k, rule), replay(negatives, k, rule))
            out.append({"rule": rule, "k": k} | {key: m[key] for key in REPORTED})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", help="an agent results file with per-candidate judgements")
    args = parser.parse_args()

    doc = json.loads(Path(args.results).read_text())
    meta = doc["meta"]
    pair_rows = doc["duplicates"]["pair_predictions"]
    marked = {r["number"] for r in pair_rows}
    negatives = [r for r in doc["predictions"] if r["number"] not in marked]
    if not any("shared_detail" in c for r in pair_rows for c in r["dup_candidates"]):
        parser.error("no per-candidate judgements (results file older than M3 iteration 3)")
    if meta.get("dup_threshold") != 0.0:
        parser.error("the replay needs a run where every issue reached the confirm step")
    rows = grid(pair_rows, negatives, meta["dup_k"])

    out_doc = {
        "kind": "dup-replay",
        "source_results": args.results,
        "source_git": meta.get("git"),
        "source_prompt_sha256": meta.get("prompt_sha256"),
        "split": meta["split"],
        "git": git_state(),
        "grid": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    out = RESULTS_DIR / f"dup-replay-{meta['split']}-{ts}.json"
    out.write_text(json.dumps(out_doc, indent=1) + "\n")
    print(out)

    def f(x: float | None) -> str:
        return "  -  " if x is None else f"{x:.3f}"

    print("rule          k  ceiling recall judge@shown absent-claims false-dup prec(pairs)")
    for s in rows:
        print(
            f"{s['rule']:13s} {s['k']:<2d} {f(s['retrieved_in_candidates'])}   {f(s['recall'])}"
            f"  {f(s['confirm_recall_when_retrieved'])}       "
            f"{f(s['proposal_rate_when_original_absent'])}         "
            f"{f(s['false_duplicate_rate'])}     {f(s['precision_on_pairs'])}"
        )


if __name__ == "__main__":
    main()
