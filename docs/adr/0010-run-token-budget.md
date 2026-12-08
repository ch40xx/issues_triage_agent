# 0010 — Per-run token budget, checked in the router before each LLM node

**Status:** accepted (M3)

## Context
Each chat call has `max_tokens`, but nothing capped a whole run. M3 adds a confirm call, and M4 will add a
draft. A runaway input (a 60k-character traceback pasted into the body) or a future loop should stop in code,
not run until the step limit.

## Decision
- **What counts:** prompt + completion tokens of every model call in the run, summed over the `usages` list
  the nodes already append to. That includes the query embedding in `find_duplicates`, which is small and
  bounded by the embedded-text recipe; one sum over one list keeps the rule simple.
- **Where it's checked:** in the routing function on every edge *into* an LLM node (`confirm_duplicate`,
  `classify` including its retry, `check_missing_info`). If the run has used at least the budget, the router
  sends it to a `budget_exceeded` node instead. That node records the stop, and `finalize` routes the issue to
  a human with the reason "token budget exceeded". Results computed so far (candidates, a confirmed duplicate,
  a label) are kept.
- **Why in the router:** the nodes stay single-purpose, the check is a pure function of the state, and the
  graph diagram shows the stop as an edge. A check inside each node would be easy to forget in the next node
  someone adds.
- **Overshoot is bounded:** the check runs before a call, so a run can go over by at most one call, and that
  call is bounded by the input cap plus its `max_tokens`. A hard pre-call estimate would need a tokenizer for
  the local model; not worth it at this scale.
- **Value: 10,000 tokens.** On dev with the per-candidate confirm step (ADR 0009, iteration 3) a run used
  p50 4.7k, p95 8.3k, max 9.4k tokens, with 0 budget stops (`agent-dev-20261208T142339.json`). The budget
  sits just above the longest real run, so it only fires on something abnormal.
- **Thinking is counted even when the server doesn't count it.** With thinking on, Ollama's `usage` reports
  only the answer's tokens and leaves the reasoning text uncounted (seen on a thinking run, locked in by
  `test_budget_counts_thinking_the_server_did_not_report`). The client records
  an estimate (`Usage.unreported_reasoning_tokens`, characters / 3, deliberately high so the budget errs
  toward stopping early) whenever a server sends reasoning text without a reasoning-token count, and
  `build.usage_tokens` adds it. The per-run totals in eval reports use the same function, so they report what
  the budget saw.

## Consequences
- A budget stop is its own outcome in results (`budget_stops`), separate from model-asked hand-offs and
  parse failures. In evals it scores like any human route.
- Experiments that need more room (k = 10 judges ten candidates) raise it explicitly (`run_eval
  --token-budget`), and the value lands in the results file's meta.
- The budget is per run, not per day or per repo. A spend cap across runs belongs with the serving layer, if
  it ever exists.
