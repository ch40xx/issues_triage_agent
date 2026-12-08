"""Plain-python metrics: few enough that a dependency (sklearn) isn't worth it."""

import random
from collections.abc import Callable, Sequence

PARSE_FAIL = "PARSE_FAIL"
ROUTED_HUMAN = "HUMAN"


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    return sum(t == p for t, p in zip(y_true, y_pred, strict=True)) / len(y_true)


def confusion(
    y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]
) -> dict[str, dict[str, int]]:
    cols = [*classes, PARSE_FAIL, ROUTED_HUMAN]
    table = {t: dict.fromkeys(cols, 0) for t in classes}
    for t, p in zip(y_true, y_pred, strict=True):
        table[t][p if p in cols else PARSE_FAIL] += 1
    return table


def per_class(
    y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]
) -> dict[str, dict[str, float]]:
    out = {}
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred, strict=True))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred, strict=True))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[c] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    return out


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]) -> float:
    # classes absent from y_true would add a meaningless 0; average over the ones present
    present = [c for c in classes if c in set(y_true)]
    scores = per_class(y_true, y_pred, present)
    return sum(s["f1"] for s in scores.values()) / len(present)


def binary(y_true: Sequence[bool], y_pred: Sequence[bool]) -> dict[str, float]:
    tp = sum(t and p for t, p in zip(y_true, y_pred, strict=True))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred, strict=True))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred, strict=True))
    correct = sum(t == p for t, p in zip(y_true, y_pred, strict=True))
    return {
        "accuracy": correct / len(y_true),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "n": len(y_true),
        "positives": sum(y_true),
    }


def bootstrap_ci[T](
    pairs: Sequence[T],
    metric: Callable[[Sequence[T]], float],
    *,
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% percentile interval. Fixed seed so the same results file always gets the same CI."""
    rng = random.Random(seed)
    scores = sorted(
        metric([pairs[rng.randrange(len(pairs))] for _ in pairs]) for _ in range(n_resamples)
    )
    return scores[int(0.025 * n_resamples)], scores[int(0.975 * n_resamples) - 1]


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile; fine for latency summaries."""
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, round(q / 100 * len(ordered)) - 1))
    return ordered[idx]


def rank_metrics(
    ranks: Sequence[int | None], ks: Sequence[int] = (1, 3, 5, 10)
) -> dict[str, float]:
    """Ranks are 1-based positions of the one right answer; None = not retrieved at all."""
    n = len(ranks)
    out = {f"hit@{k}": sum(r is not None and r <= k for r in ranks) / n for k in ks}
    out["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    return out
