# triage-agent

A GitHub issue-triage agent built with LangGraph and local LLMs. For a newly opened issue it proposes a type
label, flags missing reproduction info, suggests likely duplicates and drafts a reply. A maintainer approves
every write. It is evaluated against maintainer labels on a held-out set of real issues and compared with a
single-prompt baseline.

**Status:** Milestone 0 (scaffold). There's an API health check and an instrumented LLM client; the agent itself
isn't built yet. Eval results will appear here only once they exist in `evals/results/`.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) with `qwen3.5:9b` pulled.

```sh
make install       # uv sync --locked
make test          # unit tests, no network
make smoke         # one live call to local Ollama
make run           # API on http://localhost:8000/health
make docker-build && make docker-run
```

Configuration is through environment variables; see `.env.example`.

## Design decisions

See [`docs/adr/`](docs/adr/).
