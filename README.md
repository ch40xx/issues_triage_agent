# triage-agent

A GitHub issue-triage agent built with LangGraph and local LLMs. For a newly opened issue it proposes a type
label, flags missing reproduction info, suggests likely duplicates and drafts a reply. A maintainer approves
every write. It is evaluated against maintainer labels on a held-out set of real issues and compared with a
single-prompt baseline.

**Status:** Milestone 1 (data + baseline). The dataset is pytest issues whose type label was applied by a
maintainer, split by date into dev and holdout sets (see `evals/results/dataset-*.json` and
[ADR 0004](docs/adr/0004-pytest-and-maintainer-ground-truth.md)). A single-prompt baseline runs on it. The agent
isn't built yet, and holdout numbers will appear here once they exist in `evals/results/`.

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
make label         # hand-label missing-info on bugs
make eval-dev      # baseline on dev; `make eval` for holdout
```

Configuration is through environment variables; see `.env.example`.

## Design decisions

See [`docs/adr/`](docs/adr/).
