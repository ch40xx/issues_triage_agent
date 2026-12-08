# M3 — Duplicates + per-run token budget

## What was new
- **Embeddings + cosine search:** each issue becomes a unit vector, so cosine similarity is a dot product. The
  whole corpus (6.5k issues) is one numpy matrix, and a query is `matrix @ q` followed by a sort. At this size a
  vector database would add a service and nothing else.
- **Task prefixes:** `nomic-embed-text` expects `search_document: ` on indexed text and `search_query: ` on
  queries. Swapping the query prefix made no measurable difference on dev.
- **SQLite FTS5 + BM25:** a built-in full-text index that gives a keyword baseline with no new dependency.
  `bm25(table, w1, w2, ...)` weights columns; it returns *lower is better*, so the score is negated.
- **Retrieval metrics:** hit@k (is the original in the top k?) and MRR (mean of 1/rank). A paired bootstrap on
  the same pairs is what shows whether one retriever really beats another; two overlapping CIs don't settle it.
- **GraphQL aliases:** `i12: issue(number: 12) {...} i13: issue(number: 13) {...}` fetches ~50 issues per
  request instead of one REST call each.
- **Budget guard in the router:** the conditional-edge function that picks the next node also checks the
  token total, so "stop" is an edge in the graph, not an exception inside a node.
- **Offline replay:** retrieval is deterministic and every judgement is stored, so one run at τ = 0 tells you
  what every higher τ would have done (`evals.dup_threshold`), and, once each candidate is judged in its own
  call, one run at k = 10 tells you every smaller k and every stricter decision rule (`evals.dup_replay`).
- **Reciprocal rank fusion:** merge ranked lists by summing `1 / (c + rank)` per document; no score scales to
  reconcile. Tried, didn't help here (below).
- **A loop in the graph, not in the node:** `confirm_duplicate → (more candidates?) → confirm_duplicate`.
  Each call goes back through the router, so the budget guard sees every one.
- **Checkpointed eval rows:** append each row to a JSONL file and flush; a kill loses at most the row in flight.
- **An answer store keyed by request hash:** the same request gets the same stored answer; a miss is queued
  for someone (here, Claude Code subagents) to answer later.

## What broke or surprised
- **The ground truth was hiding in comments.** Only 3 dev pairs came from GitHub's structured fields. pytest's
  maintainers mostly wrote "Duplicate of #N" by hand, so mining maintainer comments (with a negation filter)
  gave 136 more. Reading 25 random ones found no false pairs.
- **The duplicate event lives on the original.** `MarkedAsDuplicateEvent` shows up on the canonical issue's
  timeline rather than the duplicate's, which is easy to get backwards. Querying every corpus issue covers
  both sides.
- **Bodies leak the answer.** A few duplicates' current bodies link the original, probably added after the
  fact. Those pairs are excluded and counted instead of quietly inflating recall.
- **A judge shown several candidates over-claims, and wording doesn't fix it.** With three candidates in one
  prompt the 9B model claimed a duplicate on 50% of pairs whose original wasn't even shown. A "related" bucket
  and "use same rarely" left that at 50%. One candidate per call dropped it to 23% and the false-duplicate rate
  from 0.53 to 0.16 at the same recall. The fix was structural, not verbal.
- **Most lost recall is retrieval's.** The original was in the top 3 for 41% of pairs; the judge took it 82–87%
  of the time when shown. Prompt work on the judge can't move recall past the retrieval ceiling.
- **Rank fusion looked like a dead end.** A throwaway RRF prototype (BM25 + embeddings) showed no clear gain;
  its output wasn't kept, so it's a hunch, not a result. The lever that is measured is k: the original is in
  the top 10 for 59% of pairs (`retrieval-dev-20261208T111438.json`), at one call per candidate.
- **Requiring the judge's quote to be verbatim backfired.** The model paraphrases its evidence; gating `same` on
  an exact quote halved recall for a smaller drop in false duplicates.
- **Ollama doesn't count thinking tokens.** With thinking on, `completion_tokens` covers only the JSON
  answer; the reasoning text goes unreported, so the run budget was blind to it. Fixed with an estimate from
  the reasoning text. Thinking was also much slower per call (no run kept, so no number here).
- **The eval runner, not the agent, was the bottleneck.** Runs were silent for 20+ minutes and wrote nothing
  until the end, so two stopped runs left nothing behind, and a late crash once cost a full run (hence a smoke
  run before every run). Duplicate pairs also ran classify and missing-info for answers nobody read. Fixed
  with checkpointed rows, `--resume`, progress output and a dups-only graph (ADR 0011).
- **Pick files to delete by the path a run printed, never by "newest".** `ls -t | head -1` after a failed
  smoke run deleted a real results file, and a threshold sweep was left pointing at it. Sweeps now record
  their source run's git state and prompt hash.
- **The ground truth is pessimistic.** Several "false" proposals read like real duplicates nobody marked
  (#11937 → #5621: parametrize order reversed; #11978 → #9687: an append option for the log file). The
  false-duplicate rate is an upper bound.
- **httpx logs every request at INFO.** Indexing 6.5k issues printed 100+ lines; harmless, but noisy.

## Dev iterations
All on dev, k = 3, τ = 0 unless noted. Results files are in `evals/results/`.

| iteration | confirm design | recall | false-dup rate | absent-original claims | file |
|---|---|---|---|---|---|
| 1 | 3 candidates, `{reason, duplicate_of}` | 0.32 | 0.49 | 0.54 | `agent-dev-20261208T111638` |
| 2 | 3 candidates, per-candidate verdicts + `related` | 0.36 | 0.53 | 0.50 | `agent-dev-20261208T140203` |
| 3 | one call per candidate, `{shared_detail, verdict}` | 0.33 | 0.16 | 0.23 | `agent-dev-20261208T142339` |

Label metrics didn't move across iterations (macro-F1 0.68; the classify and missing-info prompts didn't
change). The k = 10 experiment on the subagent backend is paused after its first batch (ADR 0011).
