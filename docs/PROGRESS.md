# Progress

## Current milestone
M5 — Evals: done on `milestone-5-evals`, PR #6 open; the 10-draft human audit is still pending (see Handoff).
M0–M4 are merged into `main`. Next: the audit, PR, then the M6/M7 plan.

## Milestones
- [x] M0 Scaffold: uv/ruff/pytest, FastAPI /health, `llm/client.py` with token/latency/cost logging, Dockerfile, Makefile, CI
- [x] M1 Data + baseline: fetch script, SQLite schema, label-provenance check, temporal split, duplicate ground truth, single-prompt baseline numbers
- [x] M2 Graph core: state schema, classify + missing-info nodes, pydantic structured output, max-step limit, needs-human route
- [x] M3 Duplicates + budgets: embedding index (time-filtered), find_duplicates + confirm node, per-run token budget
- [x] M4 Human in the loop: draft node, interrupt, approval endpoints, checkpoint/resume test, idempotent apply to actions table
- [x] M5 Evals: agent vs baseline on holdout, tokens/latency report in `evals/results/`, failure analysis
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

## Decisions (M4, grilling Q1–Q16)
- Actions: label + comment, no close. Comment = code template + at most one model sentence, only for a bug
  missing info or a confirmed duplicate. Changed after the first real draft: duplicate-only comments make no
  model call (the sentence repeated the template's question).
- Gate only in the served graph (`build_graph(review=True)`); evals run the draft, not the pause.
- Per-action decisions (label approve/reject/class; comment approve/reject/{text}); human-routed runs propose
  no label. Idempotency key sha256(issue, action, payload), UNIQUE. No timeout; queue oldest first.
- SqliteSaver in `data/checkpoints.sqlite`, thread_id = run_id; a `runs` table lists runs, status is read
  from the checkpoint. The subagent backend can't serve requests (503). ADR 0012.

## Decisions (M5 planning)
- Headline on local qwen for both systems, under a GPU guard (pause ≥ 80 °C, resume ≤ 70 °C). The user chose
  this over the subagent backend.
- 3 seeded passes per system; drafts scored by a Claude subagent, plus a human blind audit of 10.
- One experiment, thinking on confirm, on dev under a rule written before the runs: rejected. Reason field,
  k = 10 and 3-sample agreement deferred.
- After the runs, the user chose to write up "identical seeded passes" as a finding rather than run more
  passes across Ollama restarts. ADR 0013.

## Done
- M0: FastAPI `/health`; `llm/client.py` (one JSON log line per call: tokens, reasoning chars, latency, est. cost; thinking off by default); unit tests with an injected fake client; `make smoke` live test; two-stage Dockerfile; Makefile; GitHub Actions CI (lint + tests). ADRs 0001–0003, `docs/learnings/m0-scaffold.md`.
- M1: read-only GitHub fetcher, SQLite store, ground-truth rules, temporal split (`evals/splits/`), dataset stats, missing-info labelling (Claude + human audit, rubric v2), baseline on dev and holdout in `evals/results/`. ADRs 0004–0007, `docs/learnings/m1-data-baseline.md`.
- M2: LangGraph triage graph (prepare → classify → [bug: regex version check → LLM missing-info] → finalize), explicit human route, bounded retry, step limit, per-node usage; `run_eval --system baseline|agent`. Dev: label macro-F1 0.68 vs 0.65 (CIs overlap), `other` recall 0.30 vs 0.13, missing-info recall 0.62 vs 0.38. ADR 0008, `docs/learnings/m2-graph-core.md`.
- M3: corpus of 6.5k issues + duplicate ground truth, embedding/BM25 retrieval eval, `find_duplicates` +
  per-candidate `confirm_duplicate` loop, run token budget, offline sweeps (`dup_threshold`, `dup_replay`),
  resumable eval runs, subagent answer store. Dev (qwen, iteration 3): duplicate recall 0.33, false-duplicate
  rate 0.16 (from 0.53), label metrics unchanged. ADRs 0009–0011, `docs/learnings/m3-duplicates-budget.md`.
- M4: `draft_reply` (template + guarded `DraftAsk` sentence), `human_review` (interrupt) + `apply_actions`
  (idempotent insert) in the served graph, `actions` + `runs` tables, FastAPI approval endpoints, eval rows
  carry `proposed_comment`/`draft_status`. Tests: draft cases + guards, restart at review, re-run apply,
  crash after classify, API flow + 404/409/422/503. Manual run on local Ollama: restart while pending,
  approve with edit, re-send → 409. ~10 drafts read (notes only). ADR 0012, `docs/prd-m4.md`,
  `docs/learnings/m4-human-in-loop.md`.
  Then reviewed by two spec-only black-box testers (real API over HTTP, stub model; harnesses in the job tmp
  dir, not the repo) and a code reviewer. Fixed: link/HTML/`GH-N` guard holes, backtick breakout in the quoted
  detail, `{"text": "reject"}` read as a choice, lazy service so `/health` survives an unwritable data dir
  (confirmed with `docker run`), model error on the draft sentence → template only. Known and left open: one
  sentence not enforced; a budget stop hides the label / drops a duplicate confirmed mid-loop (ADR 0010
  wording vs M3 code).
- M5: `LLM_SEED`/`--seed`, GPU guard, `evals/report.py` (`make report` → `m5-holdout.{md,json}`, paired
  bootstrap on the F1 gap), `evals/draft_score.py` (rubric v1, export/import/audit, `draft_scores` table).
  Holdout, 3 seeded passes each (all identical): label macro-F1 0.55 vs 0.54 (gap CI −0.065 to +0.093),
  missing-info recall 0.41 vs 0.06 and precision 0.78 vs 0.50, duplicate recall 0.16 and false-duplicate
  rate 0.12, 5,028 vs 917 tokens per issue, p50 3.8 s vs 0.8 s. Drafts: Claude scorer rates 10 of 24
  sendable. Thinking on confirm rejected on dev (recall 0.31 → 0.21, 17 budget stops). Failure analysis in
  `evals/results/m5-failures.md`. ADR 0013, `docs/learnings/m5-evals.md`.

## Handoff (2026-12-09, end of M5)
- **State:** M5 is pushed on `milestone-5-evals`, PR #6 open (the user squash-merges). Still open, the user's step:
  blind-score 10 drafts with `make draft-audit RESULTS=evals/results/agent-holdout-20261208T194321.json`.
  Then rebuild the report (the `make report` line in the README, with the six holdout files listed in
  `m5-holdout.md`), replace "Human audit of 10: pending" in the README with the agreement figures, and push
  a follow-up commit. Push as before: `git -c 'credential.helper=!gh auth git-credential' push
  https://github.com/ch40xx/issues_triage_agent.git <branch>`.
- **Scores** are in `data/triage.sqlite` → `draft_scores` (run `agent-holdout-20261208T194321`, source
  `claude-opus-5-5`, 24 rows). The scorer's input/output files are in the job tmp dir, not the repo.
- **GPU:** local qwen was approved for the M5 runs only. The machine swaps when Firefox is open (14 GiB RAM,
  ~13 GiB swap used during the first run); check `free -h` before long runs.
- **Leftovers:** from the M4 manual check, `data/checkpoints.sqlite` holds 10 runs (9 pending) and `actions` has
  2 rows for #12446; to reset, delete the checkpoint file and run `DELETE FROM actions; DELETE FROM runs;`.
  The k = 10 queue under `data/llm_queue/20261208T151826/` is abandoned.
- **Working style:** unchanged. The user approves each milestone plan; routine calls inside it are mine.

## Next
- The 10-draft human audit (the user), then the PR for M5.
- M6 (MCP, stretch) or straight to M7 (ship): the user's call at planning.

## Open questions / pending decisions
- M5: cross-session noise is measured on one baseline pair only (2 of 100 labels flipped). Restarting Ollama
  between passes would measure it properly (about 1 h of GPU).
- M5: duplicate ground truth misses real duplicates (#14445 → #11115, #14079 → #13503, #13835 → #11874,
  …) and keeps one original per cluster. Re-adjudicate on dev only, never on the holdout after the fact.
- M5: missing-info only runs on predicted bugs; 5 of 10 holdout misses are bugs labelled feature/other.
  Running it on every issue changes decision Q13.
- M5: the model's draft sentence adds value in only 2 of 12 drafts (Claude scorer). Drop it to save a call?
- M4: an incomplete run (model server died mid-run) can only be continued in code (`invoke(None, config)`);
  add a retry endpoint? The duplicate's shared detail can be uninformative (`-m` on #12166): minimum length?
  Label payloads are class names (`bug`), not pytest's GitHub label names: map them when a sandbox repo exists.
- Which k? On qwen, k = 1 → 3 trades recall 0.28 → 0.33 for false duplicates 0.13 → 0.16. The k = 10 replay
  was abandoned in M5 (can't resume on M4 code). Holdout hit@3 is 0.28, so retrieval caps recall.
- The project CLAUDE.md still says "one local model for every step"; ADR 0011 allows the subagent backend for
  evals, but the M5 headline ran on local qwen.
- Rank fusion was only prototyped (no recorded result). Add it to `evals.retrieval` if retrieval gets revisited.
- `GraphRecursionError` fallback in `triage()` drops the usages spent so far (pre-existing; small).
- Baseline weak spots (holdout results file): `other` recall 0.18 (mostly called `bug`), docs recall 0.45, and missing-info almost never flagged (1 of 44 bugs). Missing-info criterion 3 (pytest version) is checkable with a regex: deterministic node in M2?
- Human/Claude labeller disagreements under v2 (12647, 13770, 13965, 14456, 15005): two are pytest's own dev checkout counted as a version. Worth a rubric note if missing-info becomes a headline metric.
- Container → host Ollama: keep `--network host`, or add a ufw rule for `docker0` → 11434? Matters for Compose in M7.
- Decided in M2: explicit `needs_human` output. 3-sample agreement is deferred to an M5 experiment.
- `bug` recall dropped (0.97 → 0.86) as `other` recall rose. Could a short reason field before the label help?
  Deferred from M5; m5-failures.md suggests the ceiling is the ground truth, not the prompt.
- The model labeller saw bodies cut at 4,000 characters; #12849's version sat past the cut. Re-label with full bodies before any final missing-info claim?

## Comfortable with
Python, PyTorch, Hugging Face, git, Docker basics, Linux/shell

## Introduced, not yet solid
FastAPI + TestClient, uvicorn, OpenAI-compatible chat API + usage, reasoning tokens, dependency injection for tests, JSON logging, pytest markers, Makefile, two-stage uv Docker builds, GitHub Actions, GitHub REST pagination + rate limits, GraphQL, httpx.MockTransport, sqlite3 upserts, tomllib, structured output (json_schema), macro-F1 + confusion matrix, bootstrap CI, PEP 695 generics, LangGraph StateGraph + reducers + conditional edges + recursion_limit, embeddings + cosine
search, SQLite FTS5/BM25, hit@k/MRR + paired bootstrap, reciprocal rank fusion, loops in a LangGraph graph,
offline replay of stored judgements, JSONL checkpoint + resume, content-addressed answer store,
LangGraph interrupt + Command(resume) + SqliteSaver checkpointer, idempotency keys, FastAPI app factory +
Annotated dependencies,
seeded sampling (`seed`), paired bootstrap on a metric gap, pre-registered decision rules, GPU-temperature
guard with hysteresis
