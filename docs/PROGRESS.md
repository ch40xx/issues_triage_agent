# Progress

## Current milestone
M0 — Scaffold: done on branch `milestone-0-scaffold`, committed locally, not pushed (PR pending your OK)

## Milestones
- [x] M0 Scaffold: uv/ruff/pytest, FastAPI /health, `llm/client.py` with token/latency/cost logging, Dockerfile, Makefile, CI
- [ ] M1 Data + baseline: fetch script, SQLite schema, label-provenance check, temporal split, duplicate ground truth, single-prompt baseline numbers
- [ ] M2 Graph core: state schema, classify + missing-info nodes, pydantic structured output, max-step limit, needs-human route
- [ ] M3 Duplicates + budgets: embedding index (time-filtered), find_duplicates + confirm node, per-run token budget
- [ ] M4 Human in the loop: draft node, interrupt, approval endpoints, checkpoint/resume test, idempotent apply to actions table
- [ ] M5 Evals: agent vs baseline on holdout, tokens/latency report in `evals/results/`, failure analysis
- [ ] M6 MCP server (stretch): FastMCP over the issue store, used from Claude Code
- [ ] M7 Ship: Docker Compose, README with real numbers only, architecture diagram, demo video

## Decisions (kickoff)
- Cut: Postgres, thread compaction (no threads at triage time), agent-via-MCP, two-model routing, hosted "hardest cases".
- Order: evals (M5) before MCP (M6); MCP is the first thing dropped if behind.
- One local model, `qwen3.5:9b`, for every step (two models don't fit in 16 GB VRAM together).
- Thinking off by default; turn on per step only if M5 evals show it helps.
- Run reporting: tokens split by step, latency p50/p95, GPU-seconds for local runs; dollars only for priced hosted runs. "Routed to human" is its own outcome.
- Eval hygiene: triage input is title + body as opened; temporal holdout; duplicate search only sees earlier issues; drop template/bot-applied labels.

## Done
- M0: FastAPI `/health`; `llm/client.py` (one JSON log line per call: tokens, reasoning chars, latency, est. cost; thinking off by default); unit tests with an injected fake client; `make smoke` live test; two-stage Dockerfile; Makefile; GitHub Actions CI (lint + tests). ADRs 0001–0003, `docs/learnings/m0-scaffold.md`.

## Next
- Push branch + open M0 PR, confirm CI green, squash-merge.
- Then M1 (plan first). Good moment for `/grilling` on repo choice and leakage rules.

## Open questions / pending decisions
- Which repo(s)? Measure in M1: pytest-dev/pytest, python-poetry/poetry, psf/black, pydantic/pydantic. Need ≥60% of closed issues with a human-applied type label.
- Container → host Ollama: keep `--network host`, or add a ufw rule for `docker0` → 11434? Matters for Compose in M7.
- "Needs human" rule for M2: explicit `needs_human` output vs 3-sample agreement.

## Comfortable with
Python, PyTorch, Hugging Face, git, Docker basics, Linux/shell

## Introduced, not yet solid
FastAPI + TestClient, uvicorn, OpenAI-compatible chat API + usage, reasoning tokens, dependency injection for tests, JSON logging, pytest markers, Makefile, two-stage uv Docker builds, GitHub Actions
