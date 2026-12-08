# triage-agent

A GitHub issue-triage agent built with LangGraph and local LLMs. For a newly opened issue it proposes a type
label, flags missing reproduction info, suggests likely duplicates and drafts a reply. A maintainer approves
every write. It is evaluated against maintainer labels on a held-out set of real issues and compared with a
single-prompt baseline.

**Status:** Milestone 1 (data + baseline) is done. The agent itself (M2+) isn't built yet.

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

## Run it

Requires [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) with `qwen3.5:9b` pulled.

```sh
make install       # uv sync --locked
make test          # unit tests, no network
make smoke         # one live call to local Ollama
make run           # API on http://localhost:8000/health
make docker-build && make docker-run

# data + baseline (needs GITHUB_TOKEN in .env)
make fetch         # issues -> data/triage.sqlite
make split         # temporal split -> evals/splits/, stats -> evals/results/
make label-audit   # blind human labels on the 20-issue audit sample
make eval-dev      # baseline on dev; `make eval` for holdout (needs labels + audit)
```

Configuration is through environment variables; see `.env.example`.

## Design decisions

See [`docs/adr/`](docs/adr/).
