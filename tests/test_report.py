import pytest

from triage_agent.evals import report

CLASSES = ("bug", "feature")
TRUE = {1: "bug", 2: "bug", 3: "feature", 4: "feature"}


def doc(kind: str, preds: dict[int, str], digest: str = "d1", seed: int = 1) -> dict:
    rows = [
        {
            "number": n,
            "true": TRUE[n],
            "pred": p,
            "missing_true": None,
            "missing_pred": None,
            "prompt_tokens": 100,
            "completion_tokens": 10,
        }
        for n, p in preds.items()
    ]
    acc = sum(r["pred"] == r["true"] for r in rows) / len(rows)
    return {
        "_path": f"{kind}-{seed}.json",
        "meta": {
            "kind": kind,
            "repo": "r",
            "split": "holdout",
            "snapshot": "s",
            "label_map_sha256": "x",
            "model": "qwen",
            "model_digest": digest,
            "llm_backend": "local",
            "prompt_sha256": kind,
            "seed": seed,
        },
        "metrics": {"label": {"accuracy": acc, "macro_f1": acc, "per_class": {}}},
        "predictions": rows,
    }


PERFECT = {1: "bug", 2: "bug", 3: "feature", 4: "feature"}
ALL_BUG = {1: "bug", 2: "bug", 3: "bug", 4: "bug"}


def test_spread_mean_min_max_and_skips_none():
    s = report.spread([0.5, None, 0.7])
    assert s["mean"] == pytest.approx(0.6)
    assert (s["min"], s["max"], s["values"]) == (0.5, 0.7, [0.5, 0.7])
    assert report.spread([None]) is None


def test_refuses_different_weights():
    with pytest.raises(report.Mismatch, match="model_digest"):
        report.check_comparable([doc("baseline", PERFECT)], [doc("agent", PERFECT, digest="d2")])


def test_refuses_different_issue_sets():
    short = {1: "bug", 2: "bug"}
    with pytest.raises(report.Mismatch, match="different issues"):
        report.check_comparable([doc("baseline", PERFECT)], [doc("agent", short)])


def test_refuses_swapped_kinds():
    with pytest.raises(report.Mismatch, match="isn't a baseline"):
        report.check_comparable([doc("agent", PERFECT)], [doc("agent", PERFECT)])


def test_paired_diff_on_same_issues():
    out = report.paired_f1_diff(
        doc("agent", PERFECT)["predictions"], doc("baseline", ALL_BUG)["predictions"], CLASSES
    )
    # perfect = 1.0; all-bug: bug f1 2/3, feature 0 → 1/3
    assert out["diff"] == pytest.approx(2 / 3)
    lo, hi = out["ci95"]
    assert lo <= out["diff"] <= hi


def test_stability_counts_issues_with_one_label():
    flip = {1: "bug", 2: "feature", 3: "feature", 4: "feature"}
    assert report.stability([doc("agent", PERFECT), doc("agent", flip)]) == 0.75


def test_build_and_render_pass_through():
    b = [doc("baseline", ALL_BUG, seed=s) for s in (1, 2)]
    a = [doc("agent", PERFECT, seed=s) for s in (1, 2)]
    rep = report.build(b, a, None, CLASSES)
    assert rep["agent"]["label"]["macro_f1"]["mean"] == 1.0
    assert rep["failures_pass1"]["agent_right_baseline_wrong"] == [3, 4]
    assert "| macro-F1 | 0.50 | 1.00 |" in report.render_md(rep)


def test_unequal_pass_counts_refused():
    with pytest.raises(report.Mismatch, match="one-to-one"):
        report.build([doc("baseline", ALL_BUG)], [doc("agent", PERFECT)] * 2, None, CLASSES)
