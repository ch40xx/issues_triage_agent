# 0009 — Duplicate search: full-history corpus, embeddings over BM25, one confirm call per candidate

**Status:** accepted (M3)

## Context
M3 adds "possible duplicate of #N" to the triage output (`docs/prd.md`). After M1 the store resolved only 18
duplicate pairs: most originals were older than the 1,348 fetched issues, and GitHub's `duplicateOf` field
only exists for recent issues. That is too few to tune retrieval or measure the confirm step.

## Decision

### Corpus and ground truth
- **A separate `corpus` table** holds every issue in the repo (6,476, pull requests excluded): title, body,
  state and creation time. It sits apart from `issues`, so fetching more history can't change the committed
  label split. A test checks that the corpus fetch leaves `issues` empty.
- **Ground-truth pairs come from three sources, strongest first:** the GraphQL `duplicateOf` field, the timeline's
  `MarkedAsDuplicateEvent`, then a "duplicate of #N" comment written by a maintainer (author association
  OWNER, MEMBER or COLLABORATOR, and not negated as in "not a duplicate of"). The source is stored per pair; a
  weaker source never overwrites a stronger one.
  - The timeline event sits on the **original's** timeline, not the duplicate's, and unmark events
    exist. Events are replayed in time order, so an unmark removes a pair and a later mark re-points it.
  - Timeline lookups are batched: one GraphQL query carries ~50 issues as aliases (`i123: issue(number: 123)`).
- **A pair counts** when the duplicate is closed and the original is in the corpus and created earlier.
  Result: 139 dev and 34 holdout pairs (135 dev after the leak filter below) (`evals/results/dataset-pytest-dev__pytest.json`). Most dev pairs
  come from maintainer comments; most holdout pairs come from `duplicateOf`.
- **Pairs use the label split's date cutoff.** Holdout pairs are not touched until M5.
- **Leak filter:** a pair whose duplicate's *current* body mentions the original (`#N` or `/issues/N`) is
  dropped from duplicate evals and counted. The body may have been edited after the issue was closed, and
  the agent would be reading the answer.

### Retrieval (code)
- **Time filter:** candidates are issues created strictly before the query issue, and never the issue itself.
  In evals that's the issue's creation time; live, it's now.
- **Embeddings, not BM25.** `nomic-embed-text` through Ollama (`llm/client.embed`, logged like chat calls),
  float32 unit vectors in SQLite, brute-force cosine in numpy (6.5k × 768 is one matrix multiply). BM25 via
  SQLite FTS5 is the baseline. On 135 dev pairs (`evals/results/retrieval-dev-20261208T111438.json`):

  | retriever | hit@1 | hit@3 | hit@10 | MRR |
  |---|---|---|---|---|
  | BM25 (title weight 2) | 0.21 | 0.30 | 0.41 | 0.28 |
  | embed title only | 0.18 | 0.28 | 0.42 | 0.26 |
  | embed title + 500 body chars | 0.26 | 0.39 | 0.54 | 0.35 |
  | **embed title + 1,500 body chars** | **0.30** | **0.41** | **0.59** | **0.39** |

  The paired bootstrap of hit@3 against BM25 for the chosen recipe is +0.02 to +0.19 (95% CI), so the gain is
  real if modest. Title-only embeddings are no better than BM25. The task prefix (`search_query:` vs
  `search_document:` on the query) makes no measurable difference; the model card's `search_query:` is kept.
- **No rank fusion, for now.** A throwaway prototype of reciprocal rank fusion (BM25 + embeddings) showed no
  clear gain over embeddings alone. Its output wasn't kept, so this is a reason not to prioritise it, not a
  result; adding fusion to `evals.retrieval` would settle it.
- **k = 3 candidates** go to the confirm step, one call each. Retrieval caps recall: the original is in the top
  3 for 41% of dev pairs, the top 5 for 46%, the top 10 for 59%. Whether a larger k pays for its extra false
  duplicates is the open M3 experiment (below).

### Confirm: one LLM call per candidate (dev iteration 3)
- `confirm_duplicate` judges **one candidate per call**: the new issue (first 1,500 body chars) against one
  earlier issue (title + first 1,500 body chars, the same length the embeddings saw), and returns
  `{shared_detail, verdict}` with verdict `same | related | different`. The graph loops back into the node
  until every candidate is judged, so the budget guard sits in front of each call. The closest `same` wins;
  its `shared_detail` is the reason shown to the maintainer.
- Why an LLM: a similarity score ranks candidates, but "the same bug" vs "the same area of the code" is a
  judgement. The prompt says most candidates are not duplicates and that sharing an error type or feature is
  not enough.
- **Why per candidate.** Shown three candidates at once (iterations 1–2, `{reason, verdicts[]}`), the 9B
  model claimed a duplicate on 50% of dev pairs whose original was *not* among the three, so the claim was
  wrong by construction, and on 53% of issues nobody marked. Rewording the prompt ("use `same` rarely", a
  `related` bucket) didn't move those numbers. Judged one at a time, with nothing to pick "the best of",
  it over-claims far less at about the same recall (`agent-dev-20261208T140203.json` vs
  `agent-dev-20261208T142339.json`, same session, k = 3, τ = 0):

  | dev (135 pairs, 158 negatives) | 3 at once | one per call |
  |---|---|---|
  | recall (original proposed) | 0.36 | 0.33 |
  | judge takes the original when shown | 0.87 | 0.82 |
  | claims a duplicate when the original isn't shown | 0.50 | 0.23 |
  | false-duplicate rate (unmarked issues) | 0.53 | 0.16 |
  | precision on pairs | 0.53 | 0.67 |

  It also removed two failure modes of the list schema: a candidate number the model wasn't shown, and one
  bad number throwing away the verdicts on the others.
- **The quoted detail is recorded, not enforced.** Code checks whether `shared_detail` really occurs in each
  text (`detail_in_new`, `detail_in_candidate`). Requiring it was tried offline (`dup-replay-dev-20261208T144448.json`):
  "same + quote found in the new issue" halves recall (0.33 → 0.19) to cut false duplicates 0.16 → 0.06; the
  model paraphrases more than it copies. Plain `same` stays the rule.
- **The graph runs duplicates first,** before classify, so M2's routing after classify is untouched.

### Threshold τ = 0 (every issue with candidates gets confirm calls)
One run at τ = 0 replays offline to any τ, because retrieval is deterministic and each judgement is stored
(`dup-threshold-dev-20261208T152240.json`, iteration 3). τ removes real and false proposals at about the same
rate: at τ = 0.80 recall falls 0.33 → 0.26 and false duplicates 0.16 → 0.13, for a third fewer confirm calls.
A maintainer approves every write, so a false proposal costs a glance; a missed duplicate costs a duplicate
thread. τ stays 0. If per-call cost matters later (a hosted model), 0.80 is the first point worth re-checking.

### Open: k (and thinking)
Each candidate's judgement is independent, so one run at k = 10 replays to every k ≤ 10
(`evals.dup_replay`). On the 9B model, within k ≤ 3: k = 1 gives recall 0.28 at false-duplicate rate 0.13,
k = 3 gives 0.33 at 0.16. The k = 10 run was moved to the subagent backend (ADR 0011) and is paused for
token budget; its first batch is answered and the rest is queued. Thinking for the confirm step is deferred
to M5, as ADR 0003 already planned.

## Consequences
- Every issue costs one embedding call (p50 ~30 ms in the retrieval results file) and up to k chat calls.
  On dev at k = 3 that is 3 confirm calls for nearly every issue, ~0.9 s each on the local 9B model; a run's
  tokens went from p95 6.7k (iteration 2) to 8.3k, still under the 10k budget (ADR 0010).
- Ground truth undercounts duplicates: an issue nobody marked counts as a non-duplicate, so the
  false-duplicate rate is pessimistic.
- Dev pairs are mostly older issues whose marks come from comments; holdout pairs are recent and mostly from
  `duplicateOf`. The holdout number in M5 may differ for that reason alone.
- Re-indexing only embeds rows whose text hash changed; switching the embedding model or recipe means a new
  index, keyed by both.
- Duplicate marks the pair builder drops are counted in the dataset stats (`duplicate_rows_unresolvable`):
  30 point from an older issue to a newer "original", 9 duplicates are still open, 5 originals aren't in the
  corpus.
