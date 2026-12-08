# Progress

## Current milestone
M3 — Duplicates + budgets: done on `milestone-3-duplicates-budget` (not pushed; PR pending). M0–M2 are merged
into `main`. Next: M4 plan (human in the loop).

## Milestones
- [x] M0 Scaffold: uv/ruff/pytest, FastAPI /health, `llm/client.py` with token/latency/cost logging, Dockerfile, Makefile, CI
- [x] M1 Data + baseline: fetch script, SQLite schema, label-provenance check, temporal split, duplicate ground truth, single-prompt baseline numbers
- [x] M2 Graph core: state schema, classify + missing-info nodes, pydantic structured output, max-step limit, needs-human route
- [x] M3 Duplicates + budgets: embedding index (time-filtered), find_duplicates + confirm node, per-run token budget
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

## Decisions (M3)
- Duplicate ground truth from `duplicateOf`, timeline events and maintainer "duplicate of #N" comments; 135 dev
  pairs after the leak filter (ADR 0009).
- Retrieval: `nomic-embed-text` on title + 1,500 body chars, earlier issues only, k = 3. BM25 is the baseline;
  rank fusion not pursued (unrecorded prototype).
- Confirm: one LLM call per candidate, `{shared_detail, verdict}`; closest `same` wins; τ = 0. The quoted
  detail is recorded, not enforced.
- Run token budget 10k, checked on every edge into an LLM node; unreported thinking tokens are estimated (ADR 0010).
- Evals: rows checkpointed + `--resume`, progress output, dups-only graph for pairs, and
  `LLM_BACKEND=local|subagent`. The user chose Claude Code subagents for evals for now (GPU overheating) and a
  hosted API for the shipped product (ADR 0011).

## Done
- M0: FastAPI `/health`; `llm/client.py` (one JSON log line per call: tokens, reasoning chars, latency, est. cost; thinking off by default); unit tests with an injected fake client; `make smoke` live test; two-stage Dockerfile; Makefile; GitHub Actions CI (lint + tests). ADRs 0001–0003, `docs/learnings/m0-scaffold.md`.
- M1: read-only GitHub fetcher, SQLite store, ground-truth rules, temporal split (`evals/splits/`), dataset stats, missing-info labelling (Claude + human audit, rubric v2), baseline on dev and holdout in `evals/results/`. ADRs 0004–0007, `docs/learnings/m1-data-baseline.md`.
- M2: LangGraph triage graph (prepare → classify → [bug: regex version check → LLM missing-info] → finalize), explicit human route, bounded retry, step limit, per-node usage; `run_eval --system baseline|agent`. Dev: label macro-F1 0.68 vs 0.65 (CIs overlap), `other` recall 0.30 vs 0.13, missing-info recall 0.62 vs 0.38. ADR 0008, `docs/learnings/m2-graph-core.md`.
- M3: corpus of 6.5k issues + duplicate ground truth, embedding/BM25 retrieval eval, `find_duplicates` +
  per-candidate `confirm_duplicate` loop, run token budget, offline sweeps (`dup_threshold`, `dup_replay`),
  resumable eval runs, subagent answer store. Dev (qwen, iteration 3): duplicate recall 0.33, false-duplicate
  rate 0.16 (from 0.53), label metrics unchanged. ADRs 0009–0011, `docs/learnings/m3-duplicates-budget.md`.

## Handoff (2026-12-08, end of M3)
- **State:** M3 is committed on `milestone-3-duplicates-budget`, not pushed. Pushing needs the user's OK; then
  open the PR and squash-merge. Push with `git -c 'credential.helper=!gh auth git-credential' push
  https://github.com/ch40xx/issues_triage_agent.git <branch>` (SSH key needs a passphrase).
- **GPU:** don't run local-model evals without asking; the machine overheats. Default for evals is now
  `BACKEND=subagent`. Spawning subagents spends the user's Claude plan: ask before anything big (a full k = 10
  dev run is ~78 batches of 40).
- **Paused experiment (k = 10 on Haiku subagents):** 3,090 requests queued in `data/llm_answers.sqlite`, the
  first batch of 40 answered and imported (`subagent:claude-haiku-5-5`). Rows dir:
  `evals/results/.partial/agent-dev-20261208T151711`; batches: `data/llm_queue/20261208T151826/`. To continue:
  one haiku subagent per batch (INSTRUCTIONS.md in the batch dir says what to write), then
  `answers import <files> --source subagent:claude-haiku-5-5`, `run_eval --resume <rows dir>` (queues the
  missing-info round), export/answer/import again, resume, then `dup_replay` on the results file.
- **Data:** `data/triage.sqlite` (issues, corpus, embeddings, duplicates, labels) and
  `data/llm_answers.sqlite` are local and gitignored.
- **Working style:** the user approves each milestone plan. Inside an approved plan, make routine calls
  yourself and say what you decided.

## Next
- Push + PR for M3 (needs the user's OK).
- M4 plan (plan mode): draft node, interrupt, approval endpoints, checkpoint/resume test, idempotent apply to the
  actions table. The draft node is a new LLM call: decide how it's evaluated on the subagent backend.

## Open questions / pending decisions
- Which k? On qwen, k = 1 → 3 trades recall 0.28 → 0.33 for false duplicates 0.13 → 0.16. The k = 10 replay
  is paused (Handoff). Thinking for confirm is deferred to M5.
- Subagent-backend numbers measure Claude, not qwen: before any agent-vs-baseline claim, run the baseline on
  the same backend (M5). The project CLAUDE.md still says "one local model for every step"; ADR 0011 changes
  that for evals.
- Rank fusion was only prototyped (no recorded result). Add it to `evals.retrieval` if retrieval gets revisited.
- `GraphRecursionError` fallback in `triage()` drops the usages spent so far (pre-existing; small).
- Baseline weak spots (holdout results file): `other` recall 0.18 (mostly called `bug`), docs recall 0.45, and missing-info almost never flagged (1 of 44 bugs). Missing-info criterion 3 (pytest version) is checkable with a regex: deterministic node in M2?
- Human/Claude labeller disagreements under v2 (12647, 13770, 13965, 14456, 15005): two are pytest's own dev checkout counted as a version. Worth a rubric note if missing-info becomes a headline metric.
- Container → host Ollama: keep `--network host`, or add a ufw rule for `docker0` → 11434? Matters for Compose in M7.
- Decided in M2: explicit `needs_human` output. 3-sample agreement is deferred to an M5 experiment.
- Ollama at temperature 0 isn't repeatable across sessions (#11346 flipped between bug and docs). M5: run each system 3×, report the spread, and try the `seed` request parameter.
- `bug` recall dropped (0.97 → 0.86) as `other` recall rose. Could a short reason field before the label help? An M5 experiment; costs tokens.
- The model labeller saw bodies cut at 4,000 characters; #12849's version sat past the cut. Re-label with full bodies before any final missing-info claim?

## Comfortable with
Python, PyTorch, Hugging Face, git, Docker basics, Linux/shell

## Introduced, not yet solid
FastAPI + TestClient, uvicorn, OpenAI-compatible chat API + usage, reasoning tokens, dependency injection for tests, JSON logging, pytest markers, Makefile, two-stage uv Docker builds, GitHub Actions, GitHub REST pagination + rate limits, GraphQL, httpx.MockTransport, sqlite3 upserts, tomllib, structured output (json_schema), macro-F1 + confusion matrix, bootstrap CI, PEP 695 generics, LangGraph StateGraph + reducers + conditional edges + recursion_limit, embeddings + cosine
search, SQLite FTS5/BM25, hit@k/MRR + paired bootstrap, reciprocal rank fusion, loops in a LangGraph graph,
offline replay of stored judgements, JSONL checkpoint + resume, content-addressed answer store
