"""Run a system (single-prompt baseline or the graph agent) on a split.

Writes evals/results/<system>-<split>-<ts>.json.
uv run python -m triage_agent.evals.run_eval --system agent --split dev --limit 50
"""

import argparse
import json
import sqlite3
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from triage_agent import baseline, rubric
from triage_agent.config import get_settings
from triage_agent.data import store
from triage_agent.data.label_missing import audit_sample
from triage_agent.data.labels import load_label_map
from triage_agent.data.split import load_split, split_path
from triage_agent.evals import metrics
from triage_agent.graph import build as agent

RESULTS_DIR = Path("evals/results")


@dataclass(frozen=True)
class Prediction:
    """What any system under test returns for one issue."""

    label: str | None
    missing_info: bool | None
    route: str = "auto"
    usages: list[dict[str, Any]] = field(default_factory=list)


PredictFn = Callable[[str, str], Prediction]


def baseline_predict(title: str, body: str) -> Prediction:
    pred, result = baseline.predict(title, body)
    usage = {"node": "baseline", **result.usage.model_dump()}
    if pred is None:
        return Prediction(None, None, "auto", [usage])
    return Prediction(pred.label, pred.missing_info, "auto", [usage])


def make_agent_predict() -> PredictFn:
    graph = agent.build_graph()  # compile once, reuse for every issue

    def predict(title: str, body: str) -> Prediction:
        r = agent.triage(title, body, graph=graph)
        return Prediction(r.label, r.missing_info, r.route, r.usages)

    return predict


SYSTEMS: dict[str, tuple[Callable[[], PredictFn], Callable[[], str]]] = {
    "baseline": (lambda: baseline_predict, baseline.prompt_sha256),
    "agent": (make_agent_predict, agent.prompt_sha256),
}


def row_label(pred: Prediction) -> str:
    # a human-routed issue is not an automatic answer, so it scores as wrong (comparable
    # with the baseline, which can't abstain); the routing rate is reported separately
    if pred.route == "human":
        return metrics.ROUTED_HUMAN
    return pred.label or metrics.PARSE_FAIL


def usage_by_node(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    nodes: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        for u in r["usages"]:
            nodes.setdefault(u["node"], []).append(u)
    return {
        node: {
            "calls": len(us),
            "prompt_tokens_total": sum(u["prompt_tokens"] for u in us),
            "completion_tokens_total": sum(u["completion_tokens"] for u in us),
            "latency_ms_p50": metrics.percentile([u["latency_ms"] for u in us], 50),
        }
        for node, us in nodes.items()
    }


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

    # list the files, not just a flag: a dirty tree is only a problem if code changed
    changed = [
        line.split(maxsplit=1)[1] for line in run("git", "status", "--porcelain").splitlines()
    ]
    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "dirty": bool(changed),
        "dirty_files": changed,
    }


def unlabeled_bugs(examples: list[dict], labels: dict) -> list[int]:
    return [e["number"] for e in examples if e["label"] == "bug" and e["number"] not in labels]


def holdout_blockers(conn: sqlite3.Connection, repo: str, split_doc: dict) -> list[str]:
    """Labels and the human audit must exist before any system output on the holdout."""
    problems = []
    unlabeled = unlabeled_bugs(split_doc["holdout"], store.missing_info_labels(conn, repo))
    if unlabeled:
        problems.append(f"{len(unlabeled)} holdout bugs have no missing-info label")
    handled = set(store.labels_by_source(conn, repo).get(store.HUMAN, {}))
    handled |= store.skipped(conn, repo)
    unaudited = [n for n in audit_sample(split_doc) if n not in handled]
    if unaudited:
        problems.append(f"{len(unaudited)} audit issues lack a human label: run `make label-audit`")
    return problems


def label_agreement(by_source: dict[str, dict[int, bool]], numbers: set[int]) -> dict[str, Any]:
    """Human vs each model labeller on the issues both labelled: is the model a usable labeller?"""
    human = by_source.get(store.HUMAN, {})
    out = {}
    for source, labels in by_source.items():
        if source == store.HUMAN:
            continue
        both = sorted(n for n in numbers if n in human and n in labels)
        agree = sum(human[n] == labels[n] for n in both)
        out[source] = {
            "n": len(both),
            "agree": agree,
            "rate": agree / len(both) if both else None,
            "disagreements": [n for n in both if human[n] != labels[n]],
        }
    return out


def evaluate(
    conn: sqlite3.Connection,
    repo: str,
    examples: list[dict],
    classes: tuple[str, ...],
    predict_fn: PredictFn = baseline_predict,
) -> dict[str, Any]:
    labels = store.missing_info_labels(conn, repo)
    rows = []
    for ex in examples:
        issue = store.get_issue(conn, repo, ex["number"])
        if issue is None:
            raise LookupError(f"issue {ex['number']} in split but not in the store")
        pred = predict_fn(issue.title, issue.body)
        costs = [u["est_cost_usd"] for u in pred.usages]
        rows.append(
            {
                "number": ex["number"],
                "true": ex["label"],
                "pred": row_label(pred),
                "route": pred.route,
                "missing_true": labels[ex["number"]][0]
                if ex["label"] == "bug" and ex["number"] in labels
                else None,
                "missing_source": labels[ex["number"]][1]
                if ex["label"] == "bug" and ex["number"] in labels
                else None,
                "missing_pred": pred.missing_info,
                "llm_calls": len(pred.usages),
                "prompt_tokens": sum(u["prompt_tokens"] for u in pred.usages),
                "completion_tokens": sum(u["completion_tokens"] for u in pred.usages),
                "latency_ms": round(sum(u["latency_ms"] for u in pred.usages), 1),
                "est_cost_usd": None if None in costs else sum(costs),
                "usages": [{k: v for k, v in u.items() if k != "model"} for u in pred.usages],
            }
        )

    y_true = [r["true"] for r in rows]
    y_pred = [r["pred"] for r in rows]
    pairs = list(zip(y_true, y_pred, strict=True))

    def macro(sample: list[tuple[str, str]]) -> float:
        return metrics.macro_f1([t for t, _ in sample], [p for _, p in sample], classes)

    # missing-info is judged on true bugs with a label (decision Q13); no answer (parse
    # failure, human route before the check) counts as wrong, not skipped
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
        "routing": {
            "human": y_pred.count(metrics.ROUTED_HUMAN),
            "human_rate": y_pred.count(metrics.ROUTED_HUMAN) / len(rows),
            # how good the automatic answers are when the system doesn't hand off
            "auto_accuracy": metrics.accuracy(
                [r["true"] for r in rows if r["route"] == "auto"],
                [r["pred"] for r in rows if r["route"] == "auto"],
            )
            if any(r["route"] == "auto" for r in rows)
            else None,
        },
        "missing_info": {
            **metrics.binary(mi_true, mi_pred),
            "rubric": rubric.VERSION,
            "label_sources": dict(Counter(r["missing_source"] for r in mi)),
            "human_skipped": sorted(store.skipped(conn, repo) & {r["number"] for r in rows}),
            "labeller_agreement": label_agreement(
                store.labels_by_source(conn, repo), {r["number"] for r in rows}
            ),
        }
        if mi
        else None,
        "usage": {
            "prompt_tokens_total": sum(r["prompt_tokens"] for r in rows),
            "completion_tokens_total": sum(r["completion_tokens"] for r in rows),
            "prompt_tokens_mean": sum(r["prompt_tokens"] for r in rows) / len(rows),
            "llm_calls_mean": sum(r["llm_calls"] for r in rows) / len(rows),
            "latency_ms_p50": metrics.percentile(latencies, 50),
            "latency_ms_p95": metrics.percentile(latencies, 95),
            # sequential calls on one gpu, so summed latency approximates gpu-seconds
            "model_seconds_total": sum(latencies) / 1000,
            "est_cost_usd_total": None if None in costs else sum(costs),
            "by_node": usage_by_node(rows),
        },
    }
    return {"metrics": summary, "predictions": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="pytest-dev/pytest")
    parser.add_argument("--db", default="data/triage.sqlite")
    parser.add_argument("--system", choices=sorted(SYSTEMS), default="agent")
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--allow-unlabeled",
        action="store_true",
        help="run on holdout before labels and the human audit are complete",
    )
    args = parser.parse_args()

    split_doc = load_split(split_path(args.repo))
    examples = split_doc[args.split][: args.limit]
    conn = store.connect(args.db)
    lm = load_label_map()
    if split_doc["label_map_sha256"] != lm.sha256:
        parser.error("label map changed since the split was built; rebuild the split")

    # decisions Q17 / ADR 0006: labels and the human audit come before holdout output
    blockers = holdout_blockers(conn, args.repo, split_doc) if args.split == "holdout" else []
    if blockers and not args.allow_unlabeled:
        parser.error("; ".join(blockers))

    settings = get_settings()
    started = datetime.now(UTC)
    t0 = time.perf_counter()
    make_predict, prompt_hash = SYSTEMS[args.system]
    result = evaluate(conn, args.repo, examples, lm.classes, make_predict())
    doc = {
        "meta": {
            "kind": args.system,
            "repo": args.repo,
            "split": args.split,
            "limit": args.limit,
            "snapshot": split_doc["snapshot"],
            "split_file": str(split_path(args.repo)),
            "label_map_sha256": lm.sha256,
            "prompt_sha256": prompt_hash(),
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
    out = RESULTS_DIR / f"{args.system}-{args.split}-{started:%Y%m%dT%H%M%S}.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["metrics"], indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
