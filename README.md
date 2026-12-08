# triage-agent

A GitHub issue-triage agent built with LangGraph and local LLMs. For a newly opened issue it proposes a type
label, flags missing reproduction info, suggests likely duplicates and drafts a reply. A maintainer approves
every write. It is evaluated against maintainer labels on a held-out set of real issues and compared with a
single-prompt baseline.

**Status:** Milestones 2–4 are done: classification, missing-info detection, duplicate search with a per-run
token budget, and a drafted reply that waits for a maintainer's approval before anything is written. The agent
hasn't been run on the holdout yet; that's M5.

## Dataset

The dataset is 260 closed pytest issues whose type label was applied by a maintainer, not by the reporter or an
issue template. They're mapped to `bug / feature / docs / other` and split by date: the newest 100 form the
holdout and the older 160 form the dev set. See
[ADR 0004](docs/adr/0004-pytest-and-maintainer-ground-truth.md) and
[`evals/results/dataset-pytest-dev__pytest.json`](evals/results/dataset-pytest-dev__pytest.json).

The missing-info ground truth covers the 44 holdout bugs. It uses a rubric based on pytest's own bug template
(ADR 0007). A Claude labeller produced the labels; a human blind-labelled a 20-issue audit sample, and human
labels take priority where they exist. Human and Claude agreed on 14 of the 19 audited issues (one was skipped).

## Baseline: one prompt, `qwen3.5:9b`, holdout (n = 100)

Source: [`evals/results/baseline-holdout-20261208T101026.json`](evals/results/baseline-holdout-20261208T101026.json)

| Metric | Value |
|---|---|
| Label accuracy | 0.65 |
| Label macro-F1 (95% bootstrap CI) | 0.56 (0.46–0.66) |
| `other` recall | 0.18 (11 of 17 predicted as `bug`) |
| Missing-info accuracy, 44 bugs (17 missing) | 0.59. The baseline flagged 1 bug as missing, and that one was wrong |
| Parse failures | 0 |
| Prompt tokens per issue (mean) | 898 |
| Latency p50 / p95 | 0.73 s / 1.19 s |

This is the bar the agent has to clear, by enough to justify its extra calls.

## Agent (M2): a LangGraph state machine

```
prepare → classify ─┬─(bug)→ check_version (regex) → check_missing_info (LLM) → finalize
                    └─(other / needs_human)───────────────────────────────────→ finalize
```
There's one LLM judgement per node. The pytest version is checked by code, not the model. Unclear issues,
invalid outputs and the step limit all route the issue to a human. See
[ADR 0008](docs/adr/0008-graph-shape.md).

**Dev set (n = 160), both systems run in the same session.** These are iteration numbers, not the final
result: the prompts were tuned on this set, for 2 rounds out of a budget of 3. Sources:
[`baseline-dev-20261208T102031.json`](evals/results/baseline-dev-20261208T102031.json) and
[`agent-dev-20261208T102710.json`](evals/results/agent-dev-20261208T102710.json).

| Metric | Baseline | Agent |
|---|---|---|
| Label macro-F1 (95% CI) | 0.65 (0.58–0.72) | 0.68 (0.60–0.75) |
| Label accuracy | 0.73 | 0.72 |
| `other` recall | 0.13 | 0.30 |
| `bug` recall | 0.97 | 0.86 |
| Missing-info accuracy / precision / recall (30 bugs, 8 missing) | 0.77 / 0.60 / 0.38 | 0.83 / 0.71 / 0.62 |
| Routed to a human | 0 | 1 |
| LLM calls / prompt tokens per issue | 1.00 / 904 | 1.48 / 1,427 |
| Latency p50 / p95 | 0.76 s / 1.23 s | 1.21 s / 2.55 s |

The label confidence intervals overlap, so the label gain isn't established yet. The missing-info gain rests on
only 8 positive examples. Both need the holdout run in M5.

## Duplicates (M3): search, then one judgement per candidate

```
prepare → find_duplicates (embeddings, earlier issues only) → confirm_duplicate ×k (LLM) → classify → …
```
Code retrieves the k = 3 most similar *earlier* issues; the model then judges each candidate in its own call
(`same` / `related` / `different`, plus the detail both issues share). Every edge into an LLM node checks a
per-run token budget first. See [ADR 0009](docs/adr/0009-duplicate-search.md) and
[ADR 0010](docs/adr/0010-run-token-budget.md).

**Dev set, `qwen3.5:9b`, iteration numbers** (135 marked duplicate pairs, 158 unmarked issues). Judging the
three candidates in one prompt over-claimed; one call per candidate fixed most of it. Sources:
[`agent-dev-20261208T140203.json`](evals/results/agent-dev-20261208T140203.json) and
[`agent-dev-20261208T142339.json`](evals/results/agent-dev-20261208T142339.json).

| Metric | 3 candidates per prompt | 1 candidate per call |
|---|---|---|
| Recall (the marked original proposed) | 0.36 | 0.33 |
| Original among the 3 retrieved (recall ceiling) | 0.41 | 0.41 |
| Claims a duplicate when the original wasn't retrieved | 0.50 | 0.23 |
| False-duplicate rate on unmarked issues (an upper bound) | 0.53 | 0.16 |
| Run tokens p50 / p95 (budget 10k) | 3.0k / 6.7k | 4.7k / 8.3k |

Most of the missing recall is retrieval's, not the judge's. Nobody marks every duplicate, so some "false"
proposals are real duplicates; the false-duplicate rate is pessimistic.

## Approval (M4): draft, pause, apply once

```
… → finalize → draft_reply → human_review (pause) → apply_actions
```
Code writes the reply: what's missing from the report (by the rubric) and "possibly a duplicate of #N". The
model adds at most one sentence that makes the ask specific to the report, and code drops that sentence if it
contains a link, an @mention or a stray issue number. Every served run then pauses. The paused state is in
SQLite, so it survives a restart. The reviewer approves, rejects or replaces the label and approves, rejects
or edits the comment. Approved actions go into a local `actions` table (never to GitHub) under a content key,
so the same write lands once however often it's retried. Evals run the draft but skip the pause. See
[ADR 0012](docs/adr/0012-human-gate.md).

```sh
make run   # needs Ollama + data/triage.sqlite (make fetch)
curl -s -X POST localhost:8000/triage -H 'content-type: application/json' -d '{"number": 12446}'
# -> {"run_id": "…", "status": "pending", "proposal": {"label": "bug", "comment": "Thanks for…", …}}
curl -s 'localhost:8000/runs?status=pending'          # the review queue, oldest first
curl -s -X POST localhost:8000/runs/<run_id>/decision -H 'content-type: application/json' \
     -d '{"label": "approve", "comment": {"text": "my edited reply"}}'
# -> {"status": "done", "applied": [{"action": "label", "status": "applied"}, …]}
# sending it again -> 409: the run is done, nothing is written twice
```
`{"title": …, "body": …}` triages pasted text instead of a stored issue. The interactive docs are at
`/docs`.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) with `qwen3.5:9b` pulled.

```sh
make install       # uv sync --locked
make test          # unit tests, no network
make smoke         # one live call to local Ollama
make run           # API on http://localhost:8000 (/docs, /health; approval flow above)
make docker-build && make docker-run

# data + baseline (needs GITHUB_TOKEN in .env)
make fetch         # issues -> data/triage.sqlite
make split         # temporal split -> evals/splits/, stats -> evals/results/
make label-audit   # blind human labels on the 20-issue audit sample
make eval-dev      # agent on dev (SYSTEM=baseline for the baseline); `make eval` = holdout
```

Evals print progress as they go and keep finished rows, so a stopped run continues with
`run_eval --resume <dir>`. `make eval-dev BACKEND=subagent` runs without the GPU: Claude Code subagents answer
the model's requests in batches (`make answers-export`, then import), which puts a different model under
test. See [ADR 0011](docs/adr/0011-eval-runs-and-backends.md).

Configuration is through environment variables; see `.env.example`.

## Design decisions

See [`docs/adr/`](docs/adr/).
