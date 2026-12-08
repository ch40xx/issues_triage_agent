# Progress

## Current milestone
M1 — Data + baseline: done on `milestone-1-data-baseline` (PR #2, stacked on PR #1). Latest commits not pushed yet. Next: merge M0, retarget + rebase M1, merge, then plan M2.

## Milestones
- [x] M0 Scaffold: uv/ruff/pytest, FastAPI /health, `llm/client.py` with token/latency/cost logging, Dockerfile, Makefile, CI
- [x] M1 Data + baseline: fetch script, SQLite schema, label-provenance check, temporal split, duplicate ground truth, single-prompt baseline numbers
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

## Decisions (M1 grilling, Q1–Q17)
- One repo: pytest. Its type labels are applied by maintainers; poetry/black/pydantic labels come from templates (ADR 0004).
- Ground truth = type label or issue type applied by a human other than the author; maintainer-filed issues excluded; 4 classes via `evals/label_map.toml`; conflicts excluded and counted.
- Current body used (edits = known limitation). Raw data stays local; split ids + stats are committed.
- Fetch: httpx + REST + GraphQL `duplicateOf`; newest-first until 260 eligible or 2,000 issues.
- Baseline = one structured-output prompt (label + missing_info); parse failures count as wrong.
- Missing-info judged on bugs only, using a 3-point rubric; `make eval` refuses the holdout until labelled (ADR 0005).
- Changed after the grilling session: a Claude subagent labels missing-info; a human blind-labels a fixed 20-issue holdout audit sample; agreement is reported (ADR 0006).
- Rubric v2: only the pytest version is required (not Python), and any reproduction a maintainer could attempt counts. Labels are stored per rubric version; skips are recorded (ADR 0007). Triggered by 11/17 agreement under v1.

## Done
- M0: FastAPI `/health`; `llm/client.py` (one JSON log line per call: tokens, reasoning chars, latency, est. cost; thinking off by default); unit tests with an injected fake client; `make smoke` live test; two-stage Dockerfile; Makefile; GitHub Actions CI (lint + tests). ADRs 0001–0003, `docs/learnings/m0-scaffold.md`.
- M1: read-only GitHub fetcher, SQLite store, ground-truth rules, temporal split (`evals/splits/`), dataset stats, missing-info labelling (Claude + human audit, rubric v2), baseline on dev and holdout in `evals/results/`. ADRs 0004–0007, `docs/learnings/m1-data-baseline.md`.

## Next
- Merge PR #1 (M0) once CI runs; then retarget PR #2 to `main`, rebase, merge.
- Plan M2 (graph core). Holdout baseline to beat: see the README table / `evals/results/baseline-holdout-20261208T101026.json`.
- Put a read-only fine-grained `GITHUB_TOKEN` in `.env` (the first fetch used the gh login token in-memory).

## Open questions / pending decisions
- Only 18 resolvable duplicate pairs in the fetched range — too few for a meaningful precision@3 in M3. Fetch further back for duplicates only (no label cap)?
- Baseline weak spots (holdout results file): `other` recall 0.18 (mostly called `bug`), docs recall 0.45, and missing-info almost never flagged (1 of 44 bugs). Missing-info criterion 3 (pytest version) is checkable with a regex: deterministic node in M2?
- Human/Claude labeller disagreements under v2 (12647, 13770, 13965, 14456, 15005): two are pytest's own dev checkout counted as a version. Worth a rubric note if missing-info becomes a headline metric.
- Container → host Ollama: keep `--network host`, or add a ufw rule for `docker0` → 11434? Matters for Compose in M7.
- "Needs human" rule for M2: explicit `needs_human` output vs 3-sample agreement.

## Comfortable with
Python, PyTorch, Hugging Face, git, Docker basics, Linux/shell

## Introduced, not yet solid
FastAPI + TestClient, uvicorn, OpenAI-compatible chat API + usage, reasoning tokens, dependency injection for tests, JSON logging, pytest markers, Makefile, two-stage uv Docker builds, GitHub Actions, GitHub REST pagination + rate limits, GraphQL, httpx.MockTransport, sqlite3 upserts, tomllib, structured output (json_schema), macro-F1 + confusion matrix, bootstrap CI, PEP 695 generics
