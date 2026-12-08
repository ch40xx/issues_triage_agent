"""Run the single-prompt baseline on a split and write evals/results/baseline-<split>-<ts>.json.

uv run python -m triage_agent.evals.run_baseline --split dev --limit 50
"""

import argparse
import json
import sqlite3
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from triage_agent import baseline
from triage_agent.config import get_settings
from triage_agent.data import store
from triage_agent.data.labels import load_label_map
from triage_agent.data.split import load_split, split_path
from triage_agent.evals import metrics
from triage_agent.llm.client import ChatResult

RESULTS_DIR = Path("evals/results")
PredictFn = Callable[[str, str], tuple[baseline.BaselinePrediction | None, ChatResult]]


def model_digest(model: str) -> str | None:
    """Ollama-only: the digest pins the exact weights; a tag like qwen3.5:9b can be re-pulled."""
    base = get_settings().llm_base_url.removesuffix("/").removesuffix("/v1")
    try:
        tags = httpx.get(f"{base}/api/tags", timeout=5).json()
    except (httpx.HTTPError, ValueError):
        return None
    return next((m["digest"] for m in tags.get("models", []) if m["name"] == model), None)


def git_state() -> dict[str, Any]:
    def run(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()

    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(run("git", "status", "-s"))}


def unlabeled_bugs(examples: list[dict], labels: dict[int, bool]) -> list[int]:
    return [e["number"] for e in examples if e["label"] == "bug" and e["number"] not in labels]


def evaluate(
    conn: sqlite3.Connection,
    repo: str,
    examples: list[dict],
    classes: tuple[str, ...],
    predict_fn: PredictFn = baseline.predict,
) -> dict[str, Any]:
    hand_labels = store.missing_info_labels(conn, repo)
    rows = []
    for ex in examples:
        issue = store.get_issue(conn, repo, ex["number"])
        if issue is None:
            raise LookupError(f"issue {ex['number']} in split but not in the store")
        pred, result = predict_fn(issue.title, issue.body)
        rows.append(
            {
                "number": ex["number"],
                "true": ex["label"],
                "pred": pred.label if pred else metrics.PARSE_FAIL,
                "missing_true": hand_labels.get(ex["number"]) if ex["label"] == "bug" else None,
                "missing_pred": pred.missing_info if pred else None,
                **result.usage.model_dump(exclude={"model"}),
            }
        )

    y_true = [r["true"] for r in rows]
    y_pred = [r["pred"] for r in rows]
    pairs = list(zip(y_true, y_pred, strict=True))

    def macro(sample: list[tuple[str, str]]) -> float:
        return metrics.macro_f1([t for t, _ in sample], [p for _, p in sample], classes)

    # missing-info is judged on true bugs with a hand label (decision Q13); a parse
    # failure counts as a wrong answer, not a skipped one
    mi = [r for r in rows if r["missing_true"] is not None]
    mi_true = [r["missing_true"] for r in mi]
    mi_pred = [
        r["missing_pred"] if r["missing_pred"] is not None else not r["missing_true"] for r in mi
    ]

    latencies = [r["latency_ms"] for r in rows]
    costs = [r["est_cost_usd"] for r in rows]
    summary = {
        "label": {
            "n": len(rows),
            "accuracy": metrics.accuracy(y_true, y_pred),
            "macro_f1": macro(pairs),
            "macro_f1_ci95": metrics.bootstrap_ci(pairs, macro),
            "per_class": metrics.per_class(y_true, y_pred, classes),
            "confusion": metrics.confusion(y_true, y_pred, classes),
            "parse_failures": y_pred.count(metrics.PARSE_FAIL),
        },
        "missing_info": metrics.binary(mi_true, mi_pred) if mi else None,
        "usage": {
            "prompt_tokens_total": sum(r["prompt_tokens"] for r in rows),
            "completion_tokens_total": sum(r["completion_tokens"] for r in rows),
            "prompt_tokens_mean": sum(r["prompt_tokens"] for r in rows) / len(rows),
            "latency_ms_p50": metrics.percentile(latencies, 50),
            "latency_ms_p95": metrics.percentile(latencies, 95),
            # sequential calls on one gpu, so summed latency approximates gpu-seconds
            "model_seconds_total": sum(latencies) / 1000,
            "est_cost_usd_total": None if None in costs else sum(costs),
        },
    }
    return {"metrics": summary, "predictions": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="pytest-dev/pytest")
    parser.add_argument("--db", default="data/triage.sqlite")
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--allow-unlabeled",
        action="store_true",
        help="run on holdout before every holdout bug has a missing-info hand label",
    )
    args = parser.parse_args()

    split_doc = load_split(split_path(args.repo))
    examples = split_doc[args.split][: args.limit]
    conn = store.connect(args.db)
    lm = load_label_map()
    if split_doc["label_map_sha256"] != lm.sha256:
        parser.error("label map changed since the split was built; rebuild the split")

    # decision Q17: hand labels come before any model output on the holdout
    missing = unlabeled_bugs(examples, store.missing_info_labels(conn, args.repo))
    if args.split == "holdout" and missing and not args.allow_unlabeled:
        parser.error(f"{len(missing)} holdout bugs lack a missing-info label; run `make label`")

    settings = get_settings()
    started = datetime.now(UTC)
    t0 = time.perf_counter()
    result = evaluate(conn, args.repo, examples, lm.classes)
    doc = {
        "meta": {
            "kind": "baseline",
            "repo": args.repo,
            "split": args.split,
            "limit": args.limit,
            "snapshot": split_doc["snapshot"],
            "split_file": str(split_path(args.repo)),
            "label_map_sha256": lm.sha256,
            "prompt_sha256": baseline.prompt_sha256(),
            "model": settings.llm_model,
            "model_digest": model_digest(settings.llm_model),
            "temperature": 0.0,
            "thinking": False,
            "git": git_state(),
            "started_at": started.isoformat(timespec="seconds"),
            "duration_s": round(time.perf_counter() - t0, 1),
        },
        **result,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"baseline-{args.split}-{started:%Y%m%dT%H%M%S}.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["metrics"], indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
