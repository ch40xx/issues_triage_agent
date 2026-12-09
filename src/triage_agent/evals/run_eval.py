"""Run a system (single-prompt baseline or the graph agent) on a split.

Writes evals/results/<system>-<split>-<ts>.json.
uv run python -m triage_agent.evals.run_eval --system agent --split dev --limit 50
"""

import argparse
import json
import os
import shutil
import sqlite3
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from triage_agent import baseline, rubric
from triage_agent.config import get_settings
from triage_agent.data import store
from triage_agent.data.label_missing import audit_sample
from triage_agent.data.labels import load_label_map
from triage_agent.data.split import load_split, split_path
from triage_agent.dups.index import DEFAULT_RECIPE
from triage_agent.dups.search import EmbeddingRetriever
from triage_agent.evals import metrics
from triage_agent.evals.gpu_guard import GpuGuard
from triage_agent.evals.meta import git_state, model_digest
from triage_agent.evals.retrieval import eval_pairs
from triage_agent.graph import build as agent

RESULTS_DIR = Path("evals/results")
# rows of a run in progress; removed once the results file is written (gitignored)
PARTIAL_DIR = RESULTS_DIR / ".partial"
# set by main() for local runs; module-level so evaluate()/evaluate_duplicates() needn't thread it
GUARD: GpuGuard | None = None


@dataclass(frozen=True)
class IssueIn:
    """What a system sees: the issue as opened, plus when (duplicate search looks only back)."""

    number: int
    title: str
    body: str
    created_at: str


@dataclass(frozen=True)
class Prediction:
    """What any system under test returns for one issue."""

    label: str | None
    missing_info: bool | None
    route: str = "auto"
    usages: list[dict[str, Any]] = field(default_factory=list)
    route_reason: str = ""
    duplicate_of: int | None = None
    dup_status: str = "disabled"
    dup_candidates: list[dict[str, Any]] = field(default_factory=list)
    dup_reason: str | None = None
    proposed_comment: str | None = None
    draft_status: str = "none"


PredictFn = Callable[[IssueIn], Prediction]


def baseline_predict(issue: IssueIn) -> Prediction:
    pred, result = baseline.predict(issue.title, issue.body)
    usage = {"node": "baseline", **result.usage.model_dump()}
    if pred is None:
        return Prediction(None, None, "auto", [usage])
    return Prediction(pred.label, pred.missing_info, "auto", [usage])


def make_agent_predict(
    conn: sqlite3.Connection,
    repo: str,
    *,
    dup_threshold: float = agent.DUP_THRESHOLD,
    dup_k: int = agent.DUP_K,
    token_budget: int = agent.RUN_TOKEN_BUDGET,
    confirm_thinking: bool = False,
    dups_only: bool = False,
) -> PredictFn:
    retriever = EmbeddingRetriever(conn, repo, DEFAULT_RECIPE, get_settings().embed_model)
    # compile once, reuse for every issue
    graph = agent.build_graph(
        retriever=retriever,
        dup_threshold=dup_threshold,
        token_budget=token_budget,
        dup_k=dup_k,
        confirm_thinking=confirm_thinking,
        dups_only=dups_only,
    )

    def predict(issue: IssueIn) -> Prediction:
        r = agent.triage(
            issue.title,
            issue.body,
            created_at=issue.created_at,
            number=issue.number,
            graph=graph,
            recursion_limit=agent.recursion_limit_for(dup_k),
        )
        return Prediction(
            r.label,
            r.missing_info,
            r.route,
            r.usages,
            r.route_reason,
            r.duplicate_of,
            r.dup_status,
            # no titles in the file: numbers, scores and judgements are enough for failure analysis
            [{k: v for k, v in c.items() if k != "title"} for c in r.dup_candidates],
            r.dup_reason,
            r.proposed_comment,
            r.draft_status,
        )

    return predict


def answer_sources(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({u["model"] for r in rows for u in r["usages"] if "model" in u})


PROMPT_HASHES: dict[str, Callable[[], str]] = {
    "baseline": baseline.prompt_sha256,
    "agent": agent.prompt_sha256,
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


class RowPending(Exception):
    """The issue needs answers nobody has written yet (subagent backend); it runs again later."""


class RunIncomplete(Exception):
    def __init__(self, pending: list[int]):
        super().__init__(f"{len(pending)} issues wait on answers")
        self.pending = pending


def check_answered(pred: Prediction) -> None:
    if any(u.get("pending") for u in pred.usages):
        raise RowPending


def load_rows(path: Path) -> dict[int, dict[str, Any]]:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a hard kill tore the line being written; that row runs again
            done[row["number"]] = row
    return done


def run_rows(
    numbers: list[int],
    make_row: Callable[[int], dict[str, Any]],
    checkpoint: Path | None,
    what: str,
) -> list[dict[str, Any]]:
    """Rows in `numbers` order. Each finished row is appended to `checkpoint` right away, so a
    stopped run keeps its work and a rerun on the same checkpoint does only what's left.

    A row still waiting on answers isn't kept, but the loop goes on: every issue queues its
    requests in one pass, then RunIncomplete says which ones to rerun once they're answered."""
    done = load_rows(checkpoint) if checkpoint else {}
    todo = [n for n in numbers if n not in done]
    t0, total, start = time.perf_counter(), len(numbers), len(numbers) - len(todo)
    out = None
    if checkpoint:
        text = checkpoint.read_text() if checkpoint.exists() else ""
        torn = bool(text) and not text.endswith("\n")
        out = checkpoint.open("a")
        if torn:
            out.write("\n")  # don't glue the next row onto a torn one
    pending = []
    try:
        for i, n in enumerate(todo, 1):
            if GUARD:
                GUARD.wait()
            try:
                row = make_row(n)
            except RowPending:
                pending.append(n)
                continue
            done[n] = row
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()
            if i == 1 or i % 10 == 0 or i == len(todo):
                # stderr, from the first row on: a silent 20-minute run looks the same as a hung one
                elapsed = time.perf_counter() - t0
                left = elapsed / i * (len(todo) - i)
                print(
                    f"{what} {start + i}/{total}  {elapsed / 60:.1f} min  "
                    f"~{left / 60:.1f} min left",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        if out:
            out.close()
    if pending:
        raise RunIncomplete(pending)
    return [done[n] for n in numbers]


def evaluate(
    conn: sqlite3.Connection,
    repo: str,
    examples: list[dict],
    classes: tuple[str, ...],
    predict_fn: PredictFn = baseline_predict,
    *,
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    labels = store.missing_info_labels(conn, repo)
    gold = {ex["number"]: ex["label"] for ex in examples}

    def make_row(number: int) -> dict[str, Any]:
        issue = store.get_issue(conn, repo, number)
        if issue is None:
            raise LookupError(f"issue {number} in split but not in the store")
        ex = {"number": number, "label": gold[number]}
        pred = predict_fn(IssueIn(issue.number, issue.title, issue.body, issue.created_at))
        check_answered(pred)
        costs = [u["est_cost_usd"] for u in pred.usages]
        return {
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
            "route_reason": pred.route_reason,
            "duplicate_of": pred.duplicate_of,
            "dup_status": pred.dup_status,
            "dup_reason": pred.dup_reason,
            "dup_candidates": pred.dup_candidates,
            # kept for reading drafts now and scoring them in M5 (ADR 0012)
            "proposed_comment": pred.proposed_comment,
            "draft_status": pred.draft_status,
            "llm_calls": len(pred.usages),
            "prompt_tokens": sum(u["prompt_tokens"] for u in pred.usages),
            "completion_tokens": sum(u["completion_tokens"] for u in pred.usages),
            "latency_ms": round(sum(u["latency_ms"] for u in pred.usages), 1),
            "est_cost_usd": None if None in costs else sum(costs),
            # model kept per call: under the subagent backend it names who answered
            "usages": pred.usages,
        }

    rows = run_rows(list(gold), make_row, checkpoint, "labels")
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
            **run_token_summary(rows),
        },
    }
    return {"metrics": summary, "predictions": rows}


def run_token_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-run totals, which is what the run budget caps (ADR 0010)."""
    per_run = [sum(agent.usage_tokens(u) for u in r["usages"]) for r in rows]
    return {
        "run_tokens_p50": metrics.percentile(per_run, 50),
        "run_tokens_p95": metrics.percentile(per_run, 95),
        "run_tokens_max": max(per_run),
        "budget_stops": sum(r.get("route_reason") == "token budget exceeded" for r in rows),
    }


def row_candidates(row: dict) -> list[dict]:
    # results files from before the rename store bare numbers under "candidates", no scores
    cands = row.get("dup_candidates", row.get("candidates", []))
    return [c if isinstance(c, dict) else {"number": c} for c in cands]


def _rate(part: list, whole: list) -> float | None:
    return len(part) / len(whole) if whole else None


def duplicate_metrics(pair_rows: list[dict], negative_rows: list[dict]) -> dict[str, Any]:
    """Pairs have one right original; negatives are issues nobody marked as a duplicate."""
    shown = {r["number"]: {c["number"] for c in row_candidates(r)} for r in pair_rows}
    retrieved = [r for r in pair_rows if r["original"] in shown[r["number"]]]
    absent = [r for r in pair_rows if r["original"] not in shown[r["number"]]]
    proposed = [r for r in pair_rows if r["duplicate_of"] is not None]
    correct = [r for r in proposed if r["duplicate_of"] == r["original"]]
    false_props = [r for r in negative_rows if r["duplicate_of"] is not None]
    all_props = len(proposed) + len(false_props)
    verdicts = Counter(
        c.get("verdict") or "none" for r in pair_rows + negative_rows for c in row_candidates(r)
    )
    return {
        "n_pairs": len(pair_rows),
        "n_negatives": len(negative_rows),
        # the ceiling on recall: the judge can only accept an original that retrieval showed it
        "retrieved_in_candidates": _rate(retrieved, pair_rows),
        "recall": _rate(correct, pair_rows),
        # the judge on its own: of the pairs where the answer was on screen, how many it took
        "confirm_recall_when_retrieved": _rate(correct, retrieved),
        # any proposal here is wrong by construction, so unlike false_duplicate_rate it can't be
        # inflated by duplicates nobody marked: the cleanest measure of the judge over-claiming
        "proposal_rate_when_original_absent": _rate(
            [r for r in absent if r["duplicate_of"] is not None], absent
        ),
        "wrong_original_on_pairs": len(proposed) - len(correct),
        "precision_on_pairs": _rate(correct, proposed),
        "false_duplicate_rate": _rate(false_props, negative_rows),
        # mixes two populations with a made-up base rate, so read it with the rates above
        "precision_pooled": len(correct) / all_props if all_props else None,
        "verdicts": dict(verdicts),
        "status_pairs": dict(Counter(r["dup_status"] for r in pair_rows)),
        "status_negatives": dict(Counter(r["dup_status"] for r in negative_rows)),
        "false_proposals": [(r["number"], r["duplicate_of"]) for r in false_props],
    }


def evaluate_duplicates(
    conn: sqlite3.Connection,
    repo: str,
    split: str,
    label_rows: list[dict[str, Any]],
    predict_fn: PredictFn,
    limit: int | None = None,
    *,
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    pairs, leaky = eval_pairs(conn, repo, split)
    by_number = {p["duplicate"]: p for p in pairs[:limit]}
    marked = set(by_number)

    def make_row(number: int) -> dict[str, Any]:
        p = by_number[number]
        pred = predict_fn(IssueIn(p["duplicate"], p["title"], p["body"], p["created_at"]))
        check_answered(pred)
        return {
            "number": p["duplicate"],
            "original": p["original"],
            "source": p["source"],
            "duplicate_of": pred.duplicate_of,
            "dup_status": pred.dup_status,
            "dup_reason": pred.dup_reason,
            "dup_candidates": pred.dup_candidates,
            "prompt_tokens": sum(u["prompt_tokens"] for u in pred.usages),
            "completion_tokens": sum(u["completion_tokens"] for u in pred.usages),
            "route_reason": None,
        }

    pair_rows = run_rows(list(by_number), make_row, checkpoint, "pairs")
    # the label set doubles as negatives; a few of its issues may be unmarked duplicates
    negatives = [r for r in label_rows if r["number"] not in marked]
    return {
        "metrics": {
            **duplicate_metrics(pair_rows, negatives),
            "excluded_body_mentions_original": leaky,
        },
        "pair_predictions": pair_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="pytest-dev/pytest")
    parser.add_argument("--db", default="data/triage.sqlite")
    parser.add_argument("--system", choices=sorted(PROMPT_HASHES), default="agent")
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--dup-threshold",
        type=float,
        default=agent.DUP_THRESHOLD,
        help="best-candidate score needed for a confirm call; inf = never confirm (M2-equivalent)",
    )
    # experiment knobs, recorded in meta; the defaults are the agent's own settings
    parser.add_argument("--dup-k", type=int, default=agent.DUP_K)
    parser.add_argument("--token-budget", type=int, default=agent.RUN_TOKEN_BUDGET)
    parser.add_argument("--confirm-thinking", action="store_true")
    parser.add_argument("--skip-dups", action="store_true", help="label set only")
    parser.add_argument("--seed", type=int, default=None, help="sampler seed (local backend)")
    parser.add_argument("--no-gpu-guard", action="store_true")
    parser.add_argument(
        "--allow-unlabeled",
        action="store_true",
        help="run on holdout before labels and the human audit are complete",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="a stopped run's rows dir (printed when it started): finish it with its own args",
    )
    args = parser.parse_args()
    resume = args.resume
    if resume:
        saved = json.loads((resume / "run.json").read_text())
        # parser defaults first: runs saved before a flag existed still resume
        args = argparse.Namespace(**{**vars(parser.parse_args([])), **saved["args"]})
        args.resume = resume
        # rows from two prompt versions in one results file would measure neither
        if saved["prompt_sha256"] != PROMPT_HASHES[args.system]():
            parser.error("prompts changed since that run started; start a new run instead")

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

    if args.seed is not None:
        os.environ["LLM_SEED"] = str(args.seed)  # the client reads it per call
    settings = get_settings()
    global GUARD
    if settings.llm_backend == "local" and not args.no_gpu_guard:
        GUARD = GpuGuard()
        if GUARD.read_temp() is None:
            print("warning: gpu guard can't read a temperature; running unguarded", file=sys.stderr)
    t0 = time.perf_counter()
    if resume:
        rows_dir, started = resume, datetime.fromisoformat(saved["started_at"])
    else:
        started = datetime.now(UTC)
        rows_dir = PARTIAL_DIR / f"{args.system}-{args.split}-{started:%Y%m%dT%H%M%S}"
        rows_dir.mkdir(parents=True)
        saved = {
            "args": {k: v for k, v in vars(args).items() if k != "resume"},
            "prompt_sha256": PROMPT_HASHES[args.system](),
            "started_at": started.isoformat(timespec="seconds"),
            "git_start": git_state(),
        }
        (rows_dir / "run.json").write_text(json.dumps(saved, indent=1) + "\n")
    print(f"rows -> {rows_dir}  (if stopped: --resume {rows_dir})", file=sys.stderr, flush=True)

    agent_kw = {
        "dup_threshold": args.dup_threshold,
        "dup_k": args.dup_k,
        "token_budget": args.token_budget,
        "confirm_thinking": args.confirm_thinking,
    }
    if args.system == "agent":
        predict = make_agent_predict(conn, args.repo, **agent_kw)
    else:
        predict = baseline_predict
    waiting: list[int] = []
    try:
        result = evaluate(
            conn, args.repo, examples, lm.classes, predict, checkpoint=rows_dir / "labels.jsonl"
        )
    except RunIncomplete as e:
        waiting += e.pending
        result = {"predictions": []}
    if args.system == "agent" and not args.skip_dups:
        try:
            result["duplicates"] = evaluate_duplicates(
                conn,
                args.repo,
                args.split,
                result["predictions"],
                make_agent_predict(conn, args.repo, dups_only=True, **agent_kw),
                args.limit,
                checkpoint=rows_dir / "pairs.jsonl",
            )
        except RunIncomplete as e:
            waiting += e.pending
    if waiting:
        # subagent backend: this pass queued what it could; answer the queue, then resume
        print(
            f"{len(waiting)} issues wait on answers. Next: "
            "`python -m triage_agent.llm.answers export`, answer the batches, `... import`, "
            f"then `run_eval --resume {rows_dir}`",
            file=sys.stderr,
        )
        sys.exit(3)
    doc = {
        "meta": {
            "kind": args.system,
            "repo": args.repo,
            "split": args.split,
            "limit": args.limit,
            "snapshot": split_doc["snapshot"],
            "split_file": str(split_path(args.repo)),
            "label_map_sha256": lm.sha256,
            "prompt_sha256": PROMPT_HASHES[args.system](),
            "llm_backend": settings.llm_backend,
            # subagent backend: whoever answered, read from the rows rather than from config
            "model": settings.llm_model
            if settings.llm_backend == "local"
            else answer_sources(result["predictions"]),
            "model_digest": model_digest(settings.llm_model)
            if settings.llm_backend == "local"
            else None,
            # stored answers carry no timing: latency figures are only real for the local backend
            "latency_measured": settings.llm_backend == "local",
            "temperature": 0.0,
            "seed": settings.llm_seed,
            "gpu_guard": GUARD.summary() if GUARD else None,
            # per llm node; only confirm_duplicate can turn it on, and only as an experiment
            "thinking": {"confirm_duplicate": args.confirm_thinking}
            if args.system == "agent"
            else False,
            **(
                {
                    "embed_model": settings.embed_model,
                    "embed_model_digest": model_digest(settings.embed_model),
                    "embed_recipe": DEFAULT_RECIPE,
                    "dup_k": args.dup_k,
                    "dup_threshold": args.dup_threshold,
                    "run_token_budget": args.token_budget,
                }
                if args.system == "agent"
                else {}
            ),
            "git_start": saved["git_start"],
            "git": git_state(),
            "started_at": started.isoformat(timespec="seconds"),
            # a resumed run's duration covers the last stretch only; model time is in usage
            "resumed": resume is not None,
            "duration_s": round(time.perf_counter() - t0, 1),
        },
        **result,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.system}-{args.split}-{started:%Y%m%dT%H%M%S}.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    shutil.rmtree(rows_dir)  # every row is in the results file now
    print(json.dumps(doc["metrics"], indent=1))
    if "duplicates" in doc:
        print(json.dumps(doc["duplicates"]["metrics"], indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
