# M2 — Graph core

## What was new
- **`StateGraph` with a `TypedDict` state:** nodes return only the keys they change; LangGraph merges them.
- **Reducers:** `usages: Annotated[list, operator.add]` makes node updates append instead of overwrite. That's
  how every LLM call leaves a per-node usage record.
- **Conditional edges:** a plain routing function decides the next node, so routing is deterministic, cheap and
  unit-testable.
- **`recursion_limit` and `GraphRecursionError`:** the step cap is passed in the call's config. The exception is
  caught and turned into a human route, so it's a stop condition rather than a crash.
- **Closures for dependencies:** nodes are built inside `build_graph(client)`, so tests inject a fake OpenAI
  client that answers per node, keyed by that node's system prompt.

## What broke or surprised
- **A test caught a silent-default bug.** When the missing-info check failed on a bug, `finalize` fell into the
  "not a bug, so not missing" branch and reported `False`. That looks like a confident answer when it should
  have been "unknown".
- **Temperature 0 isn't fully repeatable across sessions.** The same issue (#11346), prompt hash and model
  digest gave `bug` in one session and `docs` in a later one, three times running. Within a session, re-runs
  were identical. Treat a one-issue difference on dev as noise. M5 should run each system more than once and
  report the spread.
- **"Judge leniently" was too lenient.** The first missing-info prompt counted CI-run links and prose
  descriptions as reproductions. Saying what *isn't* a reproduction fixed most misses (dev iteration 2).
- **Splitting the rubric into parts risked changing the baseline.** The combined text is built from the parts and
  was checked byte for byte: the prompt hash didn't change.

## Dev iterations (budget 3, used 2)
1. `agent-dev-20261208T102308.json`: the first graph.
2. `agent-dev-20261208T102710.json`: tighter `has_repro` definition. Missing-info recall rose; labels unchanged.

The baseline was re-run in the same session for a fair comparison: `baseline-dev-20261208T102031.json`.
