# 0001 — Code lives in `src/triage_agent/`

**Status:** accepted (M0)

## Context
`uv init --package` created a `src/triage_agent/` package built by `uv_build`. The original CLAUDE.md said
`app/llm/client.py`.

## Decision
Keep the src layout. Imports are `triage_agent.*`; the API is `triage_agent.api.main:app`.

## Consequences
- Tests import the installed package, the same one the Docker image ships, so "works on my machine because of
  the current directory" bugs can't happen.
- `uv_build` works with no extra config.
- Paths are a little longer than a flat `app/`.
