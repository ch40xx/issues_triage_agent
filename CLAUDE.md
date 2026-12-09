# CLAUDE.md

## Project
GitHub issue-triage agent. For a newly opened issue in a mid-size Python OSS repo it proposes a type label, flags missing repro info, suggests duplicates, and drafts a reply. A maintainer approves every write.
- LLM decides: label, missing-info, "is this candidate really a duplicate", draft reply.
- Code decides: fetching, embedding search, graph routing, budgets, retries, approval gating, logging, cost.
- Triage input is title + body as opened. Never comments or labels: that leaks the answer into evals.
- Writes go to a local actions table (or a sandbox repo). Never to the source repo.
- One local model (`qwen3.5:9b`) for every step; thinking off unless evals show a step needs it.
- Done = agent vs single-prompt baseline on a temporal holdout, numbers in `evals/results/`, runs via Docker.
- Code lives in `src/triage_agent/` (imports: `triage_agent.*`).

Plan: `private/ROADMAP.md` (gitignored). When planning, read only the Project 1 section unless I ask for more.
The roadmap is the original plan and is partly stale: where it disagrees with the decisions in `docs/PROGRESS.md` or `docs/adr/`, those win (e.g. one model, no thread compaction, evals before MCP).
Current state: @docs/PROGRESS.md

## How we work
I'm learning LangGraph and agent engineering through this project. I need to be able to explain every part of it in an interview.

- **One milestone at a time.** Plan first (plan mode). Wait for my OK, implement, run tests, update docs, then stop. Never start the next milestone without my approval.
- **Explain before you introduce.** If something isn't listed under "Comfortable with" in PROGRESS.md, explain it in 10 lines or fewer with a minimal example before you use it.
- **`# TODO(me)` blocks are mine.** Give hints, not code.
- **When I ask for a review, review.** Don't rewrite unless I ask you to.
- Keep diffs small. One bounded change at a time.
- Each milestone is its own branch (`milestone-N-<slug>`) off `main`, opened as a PR and squash-merged when the milestone's tests pass. Never commit straight to `main`.
- `README.md` is the public front page for interviewers. Keep it accurate as features land.
- At the end of a milestone: update PROGRESS.md, add an ADR in `docs/adr/` for any design decision, and add a short note to `docs/learnings/` covering what was new and what broke.
- `brain/` is your own working memory (gotchas, in-progress notes) — write there freely, it's gitignored. It does not replace `docs/adr/` or `docs/learnings/`: those are the human-readable record for anyone reading this repo, and still get written at the end of every milestone regardless of what's in `brain/`.

## Engineering rules
- Python 3.12, `uv`, `ruff`, `pytest`, type hints, `pydantic` for schemas.
- Use deterministic code for predictable steps. Use the LLM only for ambiguous judgment calls, and justify each LLM call site.
- All model calls go through `src/triage_agent/llm/client.py`, an OpenAI-compatible client. It logs model, input/output tokens, latency and estimated cost for every call. Default is local Ollama (`http://localhost:11434/v1`); hosted models are selected by env var.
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
- `make test` — unit tests, no network (`uv run pytest -q`)
- `make lint` / `make fmt` — ruff check + format check / autofix
- `make smoke` — one live call to local Ollama
- `make run` — API with reload on :8000
- `make docker-build && make docker-run` — container on host network
- `make fetch` / `make split` — github issues → sqlite → temporal split + stats
- `make label` / `make label-audit` — human missing-info labels (full queue / 20-issue audit). Model labels go through `label_missing --export/--import` with their `--source` recorded (ADR 0006)
- `make eval-dev` / `make eval` — `SYSTEM=agent` (default) or `SYSTEM=baseline` on dev / holdout (holdout refuses until labels + audit exist). Rows are checkpointed; a stopped run continues with `run_eval --resume <dir>`
- `BACKEND=local|subagent` on the eval targets — `subagent` = no GPU: the run queues requests and exits 3; `make answers-export`, one `eval-answerer` subagent per batch (Read/Write only: no Bash or MCP; which files it reads is limited by instruction only, see ADR 0014), `python -m triage_agent.llm.answers import ... --source subagent:<model>`, then resume (ADR 0011). `make answers-status` shows the queue
- later: `docker compose up` (M7)
