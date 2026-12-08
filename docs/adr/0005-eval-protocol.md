# 0005 — Eval protocol

**Status:** accepted (M1)

## Decision
- **Split by date.** The newest 100 eligible issues are the holdout and older ones are the dev set. Prompt
  iteration happens on dev only; the holdout is run only to record numbers. Duplicate pairs count only if the
  original issue was created earlier and is in the store, so duplicate search can never "see the future".
- **Holdout gating.** `make eval` refuses to run until every holdout bug has a missing-info hand label, so those
  labels can't be influenced by model output.
- **Same output mechanism.** The baseline uses JSON-schema structured output validated by pydantic, the same
  mechanism the agent will use. A reply that fails validation counts as wrong and is reported as a separate
  parse-failure count.
- **Input as opened.** The model sees the title and the current body, with template comments stripped and
  length capped. It never sees comments or labels. Bodies may have been edited after the issue was opened; this
  is a known limitation.
- **Reproducible results.** Every results file records the model and its Ollama digest, a prompt hash covering
  the system prompt plus schema, the label-map hash, the snapshot time, the git commit and whether the tree was
  dirty, temperature 0, and thinking off.
- **Reporting.** Label macro-F1 with a 95% bootstrap interval (fixed seed), accuracy, per-class
  precision/recall/F1, a confusion matrix, and parse failures. Missing-info gets accuracy, precision and recall
  on hand-labelled bugs. Usage gets token totals, latency p50/p95, and summed model-seconds (calls run one after
  another on one GPU, so this approximates GPU-seconds). Dollar cost is reported only when the model has a
  price entry.
- **Baseline prompt effort.** The v1 prompt was written once, without looking at results. Any later tuning of
  either the baseline or the agent happens on dev, and the number of iterations is recorded, so the agent isn't
  compared against a deliberately weak baseline.

## Consequences
With 100 holdout issues the confidence intervals are wide. Claims should be read against the interval, not the
point estimate.
