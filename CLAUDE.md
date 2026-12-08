# CLAUDE.md

## Project
<!-- Filled in during kickoff: 3–5 lines on the problem, the users, and what counts as done. -->

Plan: `private/ROADMAP.md` (gitignored). When planning, read only the Project 1 section unless I ask for more.
Current state: @docs/PROGRESS.md

## How we work
I'm learning LangGraph and agent engineering through this project. I need to be able to explain every part of it in an interview.

- **One milestone at a time.** Plan first (plan mode). Wait for my OK, implement, run tests, update docs, then stop. Never start the next milestone without my approval.
- **Explain before you introduce.** If something isn't listed under "Comfortable with" in PROGRESS.md, explain it in 10 lines or fewer with a minimal example before you use it.
- **`# TODO(me)` blocks are mine.** Give hints, not code.
- **When I ask for a review, review.** Don't rewrite unless I ask you to.
- Keep diffs small. One bounded change at a time.
- `README.md` is the public front page for interviewers. Keep it accurate as features land.
- At the end of a milestone: update PROGRESS.md, add an ADR in `docs/adr/` for any design decision, and add a short note to `docs/learnings/` covering what was new and what broke.

## Engineering rules
- Python 3.12, `uv`, `ruff`, `pytest`, type hints, `pydantic` for schemas.
- Use deterministic code for predictable steps. Use the LLM only for ambiguous judgment calls, and justify each LLM call site.
- All model calls go through `app/llm/client.py`, an OpenAI-compatible client. It logs model, input/output tokens, latency and estimated cost for every call. Default is local Ollama (`http://localhost:11434/v1`); hosted models are selected by env var.
- Every graph has explicit stop conditions and a max-step limit.
- Tools with side effects need human approval and idempotency keys.
- Unit tests make no network calls; LLM responses are mocked or recorded. Evals live in `evals/` and run with `make eval`.
- No new dependency without a one-line reason.
- Secrets only in `.env`, which is git-ignored. Never hardcode keys.
- **Never write a performance, cost or accuracy number in README or docs unless it comes from `evals/results/`.**

## Context hygiene
- Don't explore the whole repo. Search, then read the specific files you need.
- Run tests through the `test-runner` subagent so only failures come back.
- Summarise long logs; don't paste them.
- Before I `/clear`, write the handoff into PROGRESS.md: what changed, what's next, and any open questions.

## Additonal Information
check: uv run ruff check && uv run pytest -q
evals: run after any prompt, model or graph change
never: push unasked, write to a real repo, print tokens
reviews: sonnet subagent for risky changes
docs: context7 before unfamiliar APIs

## Commands
<!-- Filled in during Milestone 0 -->
- `uv run pytest -q`
- `uv run ruff check . && uv run ruff format --check .`
- `make eval`
- `docker compose up`
