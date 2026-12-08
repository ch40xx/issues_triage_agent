import pytest

from triage_agent.evals import metrics

CLASSES = ("bug", "feature", "docs", "other")


def test_accuracy_and_macro_f1():
    y_true = ["bug", "bug", "feature", "docs"]
    y_pred = ["bug", "feature", "feature", "docs"]
    assert metrics.accuracy(y_true, y_pred) == 0.75
    # bug: p=1 r=.5 f1=2/3; feature: p=.5 r=1 f1=2/3; docs: 1; "other" absent -> not averaged
    assert metrics.macro_f1(y_true, y_pred, CLASSES) == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)


def test_parse_fail_counts_as_wrong_and_shows_in_confusion():
    y_true, y_pred = ["bug", "docs"], ["bug", metrics.PARSE_FAIL]
    assert metrics.accuracy(y_true, y_pred) == 0.5
    table = metrics.confusion(y_true, y_pred, CLASSES)
    assert table["docs"][metrics.PARSE_FAIL] == 1
    assert table["bug"]["bug"] == 1


def test_binary():
    got = metrics.binary([True, True, False, False], [True, False, True, False])
    assert got == {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "n": 4, "positives": 2}


def test_bootstrap_is_deterministic_and_brackets_the_point_estimate():
    pairs = [("bug", "bug")] * 70 + [("bug", "docs")] * 30

    def acc(sample):
        return sum(t == p for t, p in sample) / len(sample)

    lo, hi = metrics.bootstrap_ci(pairs, acc)
    assert (lo, hi) == metrics.bootstrap_ci(pairs, acc)
    assert lo < 0.7 < hi


def test_percentile():
    values = list(range(1, 101))
    assert metrics.percentile(values, 50) == 50
    assert metrics.percentile(values, 95) == 95


def test_rank_metrics_hits_and_mrr():
    from triage_agent.evals.metrics import rank_metrics

    m = rank_metrics([1, 2, None, 4], ks=(1, 3))
    assert m["hit@1"] == 0.25 and m["hit@3"] == 0.5
    assert m["mrr"] == (1 + 0.5 + 0.25) / 4


def test_mentions_original_catches_refs_and_links_only():
    from triage_agent.evals.retrieval import mentions_original

    assert mentions_original("t", "see #123", 123)
    assert mentions_original("t", "github.com/o/r/issues/123", 123)
    assert not mentions_original("t", "see #1234", 123)


def test_threshold_sweep_only_drops_proposals_below_the_cut():
    from triage_agent.evals.dup_threshold import at_threshold

    rows = [
        {"number": 1, "duplicate_of": 5, "dup_status": "confirmed"},
        {"number": 2, "duplicate_of": 6, "dup_status": "confirmed"},
    ]
    out = at_threshold(rows, {1: 0.9, 2: 0.6}, 0.7)
    assert [r["duplicate_of"] for r in out] == [5, None]
    assert out[1]["dup_status"] == "below_threshold"
    assert rows[1]["duplicate_of"] == 6  # input untouched


def test_sweep_reads_top_scores_from_the_rows():
    from triage_agent.evals.dup_threshold import THRESHOLDS, sweep

    def row(n, score, dup_of, original=None):
        r = {"number": n, "duplicate_of": dup_of, "dup_status": "confirmed"}
        r["dup_candidates"] = [{"number": 1, "score": score}, {"number": 2, "score": score - 0.1}]
        return r | ({"original": original} if original is not None else {})

    pairs = [row(10, 0.95, 1, original=1)]
    negatives = [row(20, 0.80, 2)]
    out = {s["threshold"]: s for s in sweep(pairs, negatives)}
    assert out[THRESHOLDS[0]]["false_duplicate_rate"] == 1.0  # 0.75: both confirmed
    assert out[0.85]["false_duplicate_rate"] == 0.0 and out[0.85]["recall"] == 1.0
    assert out[0.85]["confirm_call_rate"] == 0.5
