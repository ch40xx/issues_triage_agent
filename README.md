# triage-agent

A GitHub issue-triage agent built with LangGraph and local LLMs. For a newly opened issue it proposes a type
label, flags missing reproduction info, suggests likely duplicates and drafts a reply. A maintainer approves
every write. It is evaluated against maintainer labels on a held-out set of real issues and compared with a
single-prompt baseline.

**Status:** Milestones 2–6 are done: classification, missing-info detection, duplicate search with a per-run
token budget, a drafted reply that waits for a maintainer's approval, the agent-vs-baseline evaluation on
the holdout (below), and a read-only MCP server over the issue store for Claude Code. Next: packaging (Docker
Compose, architecture diagram, demo).

## Dataset

The dataset is 260 closed pytest issues whose type label was applied by a maintainer, not by the reporter or an
issue template. They're mapped to `bug / feature / docs / other` and split by date: the newest 100 form the
holdout and the older 160 form the dev set. See
[ADR 0004](docs/adr/0004-pytest-and-maintainer-ground-truth.md) and
[`evals/results/dataset-pytest-dev__pytest.json`](evals/results/dataset-pytest-dev__pytest.json).

The missing-info ground truth covers the 44 holdout bugs. It uses a rubric based on pytest's own bug template
(ADR 0007). A Claude labeller produced the labels; a human blind-labelled a 20-issue audit sample, and human
labels take priority where they exist. Human and Claude agreed on 14 of the 19 audited issues (one was skipped).

## Result: agent vs one prompt on the holdout (M5)

Both systems use `qwen3.5:9b` locally, on the same 100 holdout issues, with 3 seeded passes each. Source:
[`evals/results/m5-holdout.md`](evals/results/m5-holdout.md) (generated from the six results files it lists),
plus the failure analysis in [`m5-failures.md`](evals/results/m5-failures.md).

| | one prompt | agent |
|---|---|---|
| Label macro-F1 | 0.54 | 0.55 |
| Label accuracy | 0.63 | 0.64 |
| `other` recall | 0.12 | 0.18 |
| Missing-info precision / recall (44 bugs, 17 missing) | 0.50 / 0.06 | 0.78 / 0.41 |
| Duplicates: recall / false-duplicate rate (32 pairs, 99 non-duplicates) | none | 0.16 / 0.12 |
| Tokens per issue (mean) | 917 | 5,028 |
| LLM calls per issue | 1.00 | 5.62 |
| Latency p50 / p95 | 785 / 1,217 ms | 3,753 / 5,543 ms |
| GPU-seconds for 100 issues | 84 | 407 |

- **Labels: no measurable difference.** Agent − baseline macro-F1 is +0.016, with a paired bootstrap 95% CI
  of −0.065 to +0.093. The two give the same label on 90 of 100 issues. Most errors are issues that read as
  one type and were resolved as another (a reported "bug" answered as a usage question), which no system
  reading only the opening text can see.
- **Missing info is where the agent earns its cost.** A regex version check plus a dedicated judgement
  finds 7 of the 17 incomplete bug reports; the single prompt finds 1. Five of the misses are bugs the agent
  labelled `feature` or `other`, so they never reached the check.
- **Duplicates are capped by retrieval.** The real original is among the 3 retrieved candidates for 9 of 32
  pairs. Several "false" duplicates look like real duplicates that nobody marked; they're listed in the
  failure analysis and left as scored.
- **Drafted replies:** a human blind-scored a fixed sample of 10 drafts and rated all 10 sendable as is
  (rubric v1). A Claude scorer, on the same 10, agreed on "sendable" for only 5, so its stricter rate over all
  24 (10 sendable) isn't a usable stand-in for a maintainer's judgement.
- **Cost:** about 5.5× the tokens and 4.8× the GPU time of one prompt. No dollar figures: local, unpriced.
- **Repeatability:** the three seeded passes in one Ollama session came out identical. An unseeded baseline
  pass of the same prompt nine hours earlier differed on 2 of 100 labels (macro-F1 0.56), so label gaps
  under about 0.02 are noise ([ADR 0013](docs/adr/0013-m5-eval-protocol.md)).
- **Thinking on the duplicate judge was tried on dev and rejected** under a rule written in advance: it
  halved false duplicates but cut recall from 0.31 to 0.21, hit the token budget on 17 of 160 runs, and
  made each judgement about 9× slower (p50 7.8 s vs 0.85 s).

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

## MCP server (M6): the issue store from Claude Code

A small [FastMCP](https://gofastmcp.com) server (`src/triage_agent/mcp_server.py`, stdio) with three tools:
`search_issues` (keyword, BM25), `get_issue` and `find_similar` (embeddings, by issue number or free text).
Claude Code picks it up from [`.mcp.json`](.mcp.json) when opened in this repo. Try "find issues similar to
#12446".

- **Read-only, enforced:** SQLite connections open in `mode=ro`, not just with a read-only hint.
- **No answer key:** no labels, close reasons or duplicate marks in any result. Eval subagents can inherit
  the session's MCP servers, and they must not be able to look up what they're scored against.
- **No GPU for `find_similar(number)`:** it ranks with the issue's stored vector; free text falls back to
  BM25 when Ollama is down.
- **Experimental** (`TRIAGE_MCP_REVIEW=1`, set in `.mcp.json`): `list_pending_runs` and `get_run` show the
  review queue. There is no approve tool: the decision stays with a person, in the HTTP API.

The agent itself doesn't call the server; it uses the same retrievers in-process. See
[ADR 0014](docs/adr/0014-mcp-server.md).

## Run it

Requires [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) with `qwen3.5:9b` pulled.

```sh
make install       # uv sync --locked
make test          # unit tests, no network
make smoke         # one live call to local Ollama
make run           # API on http://localhost:8000 (/docs, /health; approval flow above)
make mcp           # the MCP server on stdio (Claude Code starts it itself from .mcp.json)
make docker-build && make docker-run

# data + baseline (needs GITHUB_TOKEN in .env)
make fetch         # issues -> data/triage.sqlite
make split         # temporal split -> evals/splits/, stats -> evals/results/
make label-audit   # blind human labels on the 20-issue audit sample
make eval-dev      # agent on dev (SYSTEM=baseline for the baseline); `make eval` = holdout
make eval SYSTEM=agent SEED=1   # one seeded holdout pass; the GPU guard pauses above 80 °C
make report BASELINE="b1 b2 b3" AGENT="a1 a2 a3" RETRIEVAL=r.json   # -> evals/results/m5-holdout.md
make draft-audit RESULTS=evals/results/agent-holdout-<ts>.json     # blind-score 10 drafted replies
```

Evals print progress as they go and keep finished rows, so a stopped run continues with
`run_eval --resume <dir>`. `make eval-dev BACKEND=subagent` runs without the GPU: Claude Code subagents answer
the model's requests in batches (`make answers-export`, then import), which puts a different model under
test. Batches go to the `eval-answerer` subagent, which has only Read and Write: no
shell, no MCP. Its Read isn't limited to certain paths, so staying away from the answer key in `data/` and
`evals/results/` relies on its instructions ([ADR 0014](docs/adr/0014-mcp-server.md)). See [ADR 0011](docs/adr/0011-eval-runs-and-backends.md).

Configuration is through environment variables; see `.env.example`.

## Design decisions

See [`docs/adr/`](docs/adr/).
