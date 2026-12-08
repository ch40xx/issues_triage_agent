# PRD — M3: duplicate suggestions and a per-run token budget

**Status:** draft, waiting for approval
**Milestone:** M3 (follows M2 graph core; M4 adds the draft reply and approval on top of this)

## Problem
A maintainer who triages a new pytest issue has to remember, or search for, whether it has been reported
before. Search on GitHub is keyword-only and does not rank by meaning, so duplicates are often found late, after
someone has already spent time on the report. When the triage agent suggests a duplicate it must be right:
a wrong "duplicate of #N" proposal costs a maintainer more time than no suggestion, and a careless one posted to
a reporter is rude.

The agent also has no cost ceiling. Each LLM call has `max_tokens`, but nothing caps a whole run. M3 adds
more LLM work per issue, so the run needs a budget enforced in code.

## Users
- **Maintainer (primary).** Reviews the agent's proposal for a new issue and approves or rejects it (the
  approval UI arrives in M4). Wants at most a few candidates, each with a short reason, and no false alarms.
- **Interviewer reading the repo (secondary).** Wants to see a retrieval design that is measured against a
  simple baseline and does not leak future data into the eval.

## Goals
1. For a new issue, propose **at most one** "duplicate of #N", with the top-3 retrieved candidates shown as
   evidence.
2. Search only issues that existed **before** the new issue was opened (no future leak in evals).
3. Measure retrieval and the final duplicate decision against ground truth from GitHub's own duplicate marks,
   and compare the embedding search against a keyword (BM25) baseline.
4. Stop any run that goes over its token budget and hand it to a human with that reason.
5. Keep M2 behaviour (label and missing-info) unchanged.

## Non-goals
- Closing, labelling or commenting on anything. Proposals are output only; writes and approval are M4.
- Comments or thread history as input. Triage input stays title + body as opened.
- Clustering or merging many duplicates; finding duplicates among open issues for backlog cleanup.
- Re-ranking with a cross-encoder or a second model. One chat model (ADR 0002) plus one small embedding model.
- Thread compaction (cut at kickoff: there are no threads at triage time).
- Touching the holdout. Holdout duplicate numbers are recorded in M5 with the other holdout numbers.

## User stories
- As a maintainer, when a new issue repeats an earlier one, I see "possible duplicate of #N" and the reason in
  one line, so I can check it in seconds.
- As a maintainer, when the new issue is not a duplicate, I usually see no duplicate proposal at all.
- As a maintainer, I can still see the top-3 similar issues even when the agent does not claim a duplicate,
  because related issues are useful context.
- As the operator, a run that would spend more than its token budget stops and is routed to me with
  "token budget exceeded", instead of running on.

## Requirements

### Search corpus
- Every issue in the repo (not pull requests), open or closed, with title, body and creation time.
  This is separate from the labelled eval set, so a larger corpus can never change the committed split.
- For any query issue, candidates are filtered to issues created strictly earlier, and the issue itself is
  excluded.

### Duplicate ground truth
- A pair (duplicate, original) counts when GitHub marks the issue as a duplicate of an original that exists in the
  corpus and was created earlier. Sources: the `duplicateOf` field, the timeline's "marked as duplicate" event,
  and a "duplicate of #N" comment, in that order. The source is recorded for each pair.
- Pairs are split by the same date cutoff as the label split: pairs whose duplicate falls in the holdout window
  are holdout pairs.
- Issues not marked as duplicates are treated as non-duplicates. Some of them are unmarked duplicates; this is
  a known limitation and makes the false-alarm numbers pessimistic.

### Retrieval (deterministic)
- Embedding search with a local embedding model, plus a BM25 keyword search over the same corpus as the baseline.
- Returns the top-k issues with scores. k and the text that gets embedded are chosen on dev.

### Confirm (one LLM judgement)
- One structured-output call that sees the new issue and the top-3 candidates (title plus a fixed-length body
  excerpt each) and returns either one candidate number or none, plus a one-line reason.
- A number that is not one of the candidates counts as invalid output.
- Why an LLM here: similarity scores rank candidates but cannot tell "same bug" from "same area of the code".
  That is a judgement call.

### Token budget
- A per-run token budget (prompt + completion, all LLM calls) enforced in code before each LLM call.
- Going over the budget routes the run to a human with the reason recorded. Partial results already computed
  are kept.
- The budget value is set from the dev distribution of run sizes and recorded in an ADR.

### Observability
- Every embedding and chat call goes through `llm/client.py`, which logs model, tokens, latency and cost.
- Results files keep per-node usage, and add retrieval and duplicate metrics plus the count of budget stops.

## Success metrics (measured on dev in M3, on holdout in M5)
| Metric | Why it matters |
|---|---|
| Retrieval hit@1, hit@3, hit@10 and MRR, embeddings vs BM25 | Does semantic search find the original at all, and does it beat keywords? |
| Duplicate precision: proposals that name the right original | A wrong proposal is the expensive failure |
| Duplicate recall: marked duplicates where the right original is proposed | Value delivered |
| False-duplicate rate on non-duplicate issues | Noise a maintainer has to dismiss |
| Tokens, latency p50/p95 per node, and budget-stop count | Cost of the feature |
| Label macro-F1 and missing-info recall on dev, before vs after | No regression from M2 |

Targets are set after the dev numbers exist and are written down before the holdout run. No number goes into
README or docs unless it comes from `evals/results/`.

## Risks
- **Too few duplicate pairs.** The current store resolves only 18 pairs (`evals/results/dataset-*.json`). The
  milestone starts with a measurement of how many pairs the full repo history gives. If the holdout window stays
  small, holdout duplicate metrics are reported with their interval and treated as indicative.
- **Old issues differ from new ones.** Most extra pairs will be older than the label dev set. Fine for dev tuning;
  the holdout stays the most recent window.
- **The confirm step over-claims.** Mitigated by measuring the false-duplicate rate and by allowing "none".
- **Embedding-model drift.** The embedding model name and its Ollama digest are recorded in every results file.

## Open questions
- How many holdout duplicate pairs exist once the full corpus is in? This decides whether holdout duplicate
  metrics are a headline number or a footnote.
- Should the confirm call run for every issue, or only when the top retrieval score passes a threshold tuned on
  dev? The threshold saves calls but adds a tuning knob.
