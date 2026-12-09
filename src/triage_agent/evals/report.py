"""Agent vs baseline over several passes of one split (ADR 0013).

uv run python -m triage_agent.evals.report --baseline b1.json b2.json b3.json \
    --agent a1.json a2.json a3.json --retrieval retrieval-holdout-<ts>.json
Writes evals/results/<name>.json and .md. Every number comes from the results files given.
"""

import argparse
import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from triage_agent.data import store
from triage_agent.data.labels import load_label_map
from triage_agent.evals import draft_score, metrics

RESULTS_DIR = Path("evals/results")
# the agent's retriever (DEFAULT_RECIPE, query prefix): the no-llm reference for duplicates
AGENT_RETRIEVER = "embed:title+body1500:search_query"
# must match across every file, or the passes aren't measuring the same thing
SAME_META = (
    "repo",
    "split",
    "snapshot",
    "label_map_sha256",
    "model",
    "model_digest",
    "llm_backend",
)


class Mismatch(ValueError):
    pass


def check_comparable(baseline: list[dict], agent: list[dict]) -> None:
    docs = baseline + agent
    for key in SAME_META:
        seen = {json.dumps(d["meta"].get(key)) for d in docs}
        if len(seen) > 1:
            raise Mismatch(f"meta.{key} differs across files: {sorted(seen)}")
    for kind, group in (("baseline", baseline), ("agent", agent)):
        if any(d["meta"]["kind"] != kind for d in group):
            raise Mismatch(f"a --{kind} file isn't a {kind} run")
        if len({d["meta"]["prompt_sha256"] for d in group}) > 1:
            raise Mismatch(f"{kind} passes ran different prompts")
    numbers = {frozenset(r["number"] for r in d["predictions"]) for d in docs}
    if len(numbers) > 1:
        raise Mismatch("passes cover different issues")


def spread(values: Sequence[float | None]) -> dict[str, Any] | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals), "values": vals}


def _get(doc: dict, *path: str) -> Any:
    cur: Any = doc
    for p in path:
        if cur is None:
            return None
        cur = cur.get(p)
    return cur


def run_tokens(row: dict) -> int:
    return row["prompt_tokens"] + row["completion_tokens"]


def system_summary(docs: list[dict], classes: Sequence[str]) -> dict[str, Any]:
    def each(*path: str) -> dict[str, Any] | None:
        return spread([_get(d, "metrics", *path) for d in docs])

    by_node: dict[str, dict[str, list[float]]] = {}
    for d in docs:
        n = len(d["predictions"])
        for node, u in (_get(d, "metrics", "usage", "by_node") or {}).items():
            slot = by_node.setdefault(
                node, {"calls_per_issue": [], "tokens_per_issue": [], "p50": []}
            )
            slot["calls_per_issue"].append(u["calls"] / n)
            tokens = u["prompt_tokens_total"] + u["completion_tokens_total"]
            slot["tokens_per_issue"].append(tokens / n)
            slot["p50"].append(u["latency_ms_p50"])
    per_issue = [[run_tokens(r) for r in d["predictions"]] for d in docs]
    return {
        "passes": len(docs),
        "files": [d["_path"] for d in docs],
        "seeds": [d["meta"].get("seed") for d in docs],
        "label": {
            "macro_f1": each("label", "macro_f1"),
            "accuracy": each("label", "accuracy"),
            "recall": {c: each("label", "per_class", c, "recall") for c in classes},
            "parse_failures": each("label", "parse_failures"),
        },
        "human_rate": spread([_get(d, "metrics", "routing", "human_rate") or 0.0 for d in docs]),
        "missing_info": {
            k: each("missing_info", k)
            for k in ("precision", "recall", "accuracy", "n", "positives")
        },
        "cost": {
            "tokens_per_issue_mean": spread([sum(t) / len(t) for t in per_issue]),
            "tokens_per_issue_p95": spread([metrics.percentile(t, 95) for t in per_issue]),
            "llm_calls_mean": each("usage", "llm_calls_mean"),
            "latency_ms_p50": each("usage", "latency_ms_p50"),
            "latency_ms_p95": each("usage", "latency_ms_p95"),
            "model_seconds_total": each("usage", "model_seconds_total"),
            "budget_stops": each("usage", "budget_stops"),
            "gpu_paused_s": spread([_get(d, "meta", "gpu_guard", "paused_s") for d in docs]),
            "gpu_max_temp_c": spread([_get(d, "meta", "gpu_guard", "max_temp_c") for d in docs]),
            "by_node": {
                node: {k: spread(v) for k, v in slot.items()} for node, slot in by_node.items()
            },
        },
        "label_stable_across_passes": stability(docs),
    }


def stability(docs: list[dict]) -> float:
    """Share of issues with one label in every pass: how repeatable the system is."""
    labels: dict[int, set[str]] = {}
    for d in docs:
        for r in d["predictions"]:
            labels.setdefault(r["number"], set()).add(r["pred"])
    return sum(len(v) == 1 for v in labels.values()) / len(labels)


def paired_f1_diff(
    agent_rows: list[dict], base_rows: list[dict], classes: Sequence[str]
) -> dict[str, Any]:
    """Agent − baseline macro-F1 on the same issues, resampling issues (both systems together)."""
    base = {r["number"]: r["pred"] for r in base_rows}
    triples = [(r["true"], r["pred"], base[r["number"]]) for r in agent_rows]

    def diff(sample: Sequence[tuple[str, str, str]]) -> float:
        y = [t for t, _, _ in sample]
        return metrics.macro_f1(y, [a for _, a, _ in sample], classes) - metrics.macro_f1(
            y, [b for _, _, b in sample], classes
        )

    return {"diff": diff(triples), "ci95": metrics.bootstrap_ci(triples, diff)}


def duplicates_summary(agent: list[dict], retrieval: dict | None) -> dict[str, Any]:
    keys = (
        "recall",
        "precision_on_pairs",
        "false_duplicate_rate",
        "retrieved_in_candidates",
        "proposal_rate_when_original_absent",
    )
    out: dict[str, Any] = {
        k: spread([_get(d, "duplicates", "metrics", k) for d in agent]) for k in keys
    }
    out["n_pairs"] = _get(agent[0], "duplicates", "metrics", "n_pairs")
    out["n_negatives"] = _get(agent[0], "duplicates", "metrics", "n_negatives")
    if retrieval is not None:
        res = retrieval["results"][AGENT_RETRIEVER]
        # top-1 as the answer, always proposed: recall = hit@1, and every negative is a false dup
        out["retrieval_only"] = {
            "file": retrieval["_path"],
            "n_pairs": retrieval["n_pairs"],
            "hit@1": res["hit@1"],
            "hit@3": res["hit@3"],
            "bm25_hit@1": retrieval["results"]["bm25"]["hit@1"],
            "bm25_hit@3": retrieval["results"]["bm25"]["hit@3"],
        }
    return out


def draft_summary(agent: list[dict]) -> dict[str, Any]:
    return {
        "status_per_pass": [
            dict(Counter(r.get("draft_status", "none") for r in d["predictions"])) for d in agent
        ],
    }


def failures(agent_doc: dict, base_doc: dict) -> dict[str, Any]:
    """Pass-1 errors with issue numbers, for reading rows by hand (m5-failures.md)."""
    rows = agent_doc["predictions"]
    base = {r["number"]: r["pred"] for r in base_doc["predictions"]}
    pairs = _get(agent_doc, "duplicates", "pair_predictions") or []
    return {
        "label_wrong": [
            {
                "number": r["number"],
                "true": r["true"],
                "agent": r["pred"],
                "baseline": base[r["number"]],
            }
            for r in rows
            if r["pred"] != r["true"]
        ],
        "baseline_right_agent_wrong": sorted(
            r["number"] for r in rows if r["pred"] != r["true"] and base[r["number"]] == r["true"]
        ),
        "agent_right_baseline_wrong": sorted(
            r["number"] for r in rows if r["pred"] == r["true"] and base[r["number"]] != r["true"]
        ),
        "missing_info_missed": sorted(
            r["number"] for r in rows if r["missing_true"] is True and r["missing_pred"] is not True
        ),
        "missing_info_false_flag": sorted(
            r["number"] for r in rows if r["missing_true"] is False and r["missing_pred"] is True
        ),
        "false_duplicates": [
            [r["number"], r["duplicate_of"]] for r in rows if r.get("duplicate_of") is not None
        ],
        "missed_duplicates": [
            [r["number"], r["original"], r["duplicate_of"]]
            for r in pairs
            if r["duplicate_of"] != r["original"]
        ],
    }


def build(
    baseline: list[dict],
    agent: list[dict],
    retrieval: dict | None,
    classes: Sequence[str],
    draft_scores: dict | None = None,
) -> dict[str, Any]:
    check_comparable(baseline, agent)
    if len(baseline) != len(agent):
        raise Mismatch("pair passes one-to-one: give as many baseline files as agent files")
    return {
        "split": baseline[0]["meta"]["split"],
        "model": baseline[0]["meta"]["model"],
        "model_digest": baseline[0]["meta"]["model_digest"],
        "llm_backend": baseline[0]["meta"].get("llm_backend"),
        "n_issues": len(baseline[0]["predictions"]),
        "agent_config": {
            k: agent[0]["meta"].get(k)
            for k in ("thinking", "dup_k", "dup_threshold", "run_token_budget", "embed_recipe")
        },
        "baseline": system_summary(baseline, classes),
        "agent": system_summary(agent, classes),
        "macro_f1_diff_by_pass": [
            paired_f1_diff(a["predictions"], b["predictions"], classes)
            for a, b in zip(agent, baseline, strict=True)
        ],
        "duplicates": duplicates_summary(agent, retrieval),
        "drafts": draft_summary(agent),
        "failures_pass1": failures(agent[0], baseline[0]),
        "draft_scores": draft_scores,
    }


def _fmt(s: dict | None, pct: bool = True, digits: int = 2) -> str:
    if s is None:
        return "–"
    f: Callable[[float], str] = (lambda v: f"{v:.{digits}f}") if pct else (lambda v: f"{v:,.0f}")
    if s["min"] == s["max"]:
        return f(s["mean"])
    return f"{f(s['mean'])} ({f(s['min'])}–{f(s['max'])})"


def render_md(rep: dict[str, Any]) -> str:
    b, a = rep["baseline"], rep["agent"]
    lines = [
        f"# Agent vs baseline: {rep['split']} ({rep['n_issues']} issues, {a['passes']} passes)",
        "",
        f"Model `{rep['model']}` ({rep['llm_backend']}), seeds {a['seeds']}. "
        "Cells: mean over passes (min–max). Generated by `triage_agent.evals.report`.",
        "",
        "## Labels",
        "| metric | baseline | agent |",
        "|---|---|---|",
        f"| macro-F1 | {_fmt(b['label']['macro_f1'])} | {_fmt(a['label']['macro_f1'])} |",
        f"| accuracy | {_fmt(b['label']['accuracy'])} | {_fmt(a['label']['accuracy'])} |",
    ]
    for c in b["label"]["recall"]:
        lines.append(
            f"| recall `{c}` | {_fmt(b['label']['recall'][c])} | {_fmt(a['label']['recall'][c])} |"
        )
    lines += [
        f"| routed to human | {_fmt(b['human_rate'])} | {_fmt(a['human_rate'])} |",
        f"| same label in all passes | {b['label_stable_across_passes']:.2f} "
        f"| {a['label_stable_across_passes']:.2f} |",
        "",
        "Agent − baseline macro-F1, paired bootstrap 95% CI, per pass: "
        + "; ".join(
            f"{d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
            for d in rep["macro_f1_diff_by_pass"]
        ),
        "",
        "## Missing info (true bugs only)",
        "| metric | baseline | agent |",
        "|---|---|---|",
    ]
    for k in ("precision", "recall", "accuracy"):
        lines.append(f"| {k} | {_fmt(b['missing_info'][k])} | {_fmt(a['missing_info'][k])} |")
    n, pos = a["missing_info"]["n"], a["missing_info"]["positives"]
    lines += [
        f"\nn = {_fmt(n, pct=False)} bugs, {_fmt(pos, pct=False)} missing info.",
        "",
        "## Duplicates (agent only; the baseline has no duplicate step)",
    ]
    d = rep["duplicates"]
    lines += [
        f"{d['n_pairs']} duplicate pairs, {d['n_negatives']} issues not marked duplicate.",
        "",
        "| metric | agent |",
        "|---|---|",
    ]
    for k in (
        "recall",
        "precision_on_pairs",
        "false_duplicate_rate",
        "retrieved_in_candidates",
        "proposal_rate_when_original_absent",
    ):
        lines.append(f"| {k} | {_fmt(d[k])} |")
    if r := d.get("retrieval_only"):
        lines += [
            "",
            f"Retrieval only, no LLM ({r['n_pairs']} pairs): embedding hit@1 {r['hit@1']:.2f}, "
            f"hit@3 {r['hit@3']:.2f}; BM25 hit@1 {r['bm25_hit@1']:.2f}, "
            f"hit@3 {r['bm25_hit@3']:.2f}. "
            "Proposing top-1 every time would have recall = hit@1 and flag every negative.",
        ]
    lines += [
        "",
        "## Cost per issue",
        "| metric | baseline | agent |",
        "|---|---|---|",
    ]
    for k, label in (
        ("tokens_per_issue_mean", "tokens / issue (mean)"),
        ("tokens_per_issue_p95", "tokens / issue (p95)"),
        ("llm_calls_mean", "LLM calls / issue"),
        ("latency_ms_p50", "latency ms (p50)"),
        ("latency_ms_p95", "latency ms (p95)"),
        ("model_seconds_total", "GPU-seconds, whole split"),
    ):
        frac = k == "llm_calls_mean"  # 5.49 calls shouldn't print as 5
        lines.append(f"| {label} | {_fmt(b['cost'][k], frac)} | {_fmt(a['cost'][k], frac)} |")
    lines += [
        "",
        "Agent by node (per issue, mean over passes):",
        "",
        "| node | calls | tokens | latency ms p50 |",
        "|---|---|---|---|",
    ]
    for node, s in a["cost"]["by_node"].items():
        lines.append(
            f"| {node} | {_fmt(s['calls_per_issue'])} | {_fmt(s['tokens_per_issue'], pct=False)} "
            f"| {_fmt(s['p50'], pct=False)} |"
        )
    lines += [
        "",
        f"Budget stops (agent): {_fmt(a['cost']['budget_stops'], pct=False)}. "
        f"GPU guard pauses: baseline {_fmt(b['cost']['gpu_paused_s'], pct=False)} s, "
        f"agent {_fmt(a['cost']['gpu_paused_s'], pct=False)} s; "
        f"max {_fmt(a['cost']['gpu_max_temp_c'], pct=False)} °C. No dollars: local, unpriced.",
    ]
    if scores := rep.get("draft_scores"):
        lines += ["", "## Drafts (agent pass 1)", "", render_draft_scores(scores)]
    lines += ["", "## Files", *[f"- `{p}`" for p in b["files"] + a["files"]], ""]
    return "\n".join(lines)


def render_draft_scores(scores: dict[str, Any]) -> str:
    crit = draft_score.CRITERIA
    lines = [
        f"{scores['n_drafts']} drafts, rubric {scores['rubric']} (`evals/draft_score.py`). "
        "Share scored yes (n judged).",
        "",
        "| scorer | " + " | ".join(crit) + " |",
        "|---|" + "---|" * len(crit),
    ]
    for source, r in scores["by_source"].items():
        cells = [
            f"{r[c]['rate']:.2f} ({r[c]['n']})" if r[c]["rate"] is not None else "–" for c in crit
        ]
        lines.append(f"| {source} | " + " | ".join(cells) + " |")
    for source, agr in scores["human_agreement"].items():
        cells = [f"{agr[c]:.2f}" if agr[c] is not None else "–" for c in crit]
        lines.append(f"| human = {source} (n {agr['n']}) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load(paths: Sequence[Path]) -> list[dict]:
    docs = []
    for p in paths:
        d = json.loads(p.read_text())
        d["_path"] = str(p)
        docs.append(d)
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--agent", type=Path, nargs="+", required=True)
    parser.add_argument("--retrieval", type=Path)
    parser.add_argument("--name", default=None, help="output name; default m5-<split>")
    parser.add_argument("--db", default="data/triage.sqlite", help="draft scores of agent pass 1")
    args = parser.parse_args()
    retrieval = load([args.retrieval])[0] if args.retrieval else None
    agent = load(args.agent)
    run = draft_score.run_name(args.agent[0])
    by_source = draft_score.scores_by_source(store.connect(args.db), run)
    scores = (
        draft_score.summarize(by_source, len(draft_score.drafts(agent[0]))) if by_source else None
    )
    rep = build(load(args.baseline), agent, retrieval, load_label_map().classes, scores)
    name = args.name or f"m5-{rep['split']}"
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(rep, indent=1) + "\n")
    (RESULTS_DIR / f"{name}.md").write_text(render_md(rep))
    print(f"wrote {RESULTS_DIR / name}.{{json,md}}")


if __name__ == "__main__":
    main()
