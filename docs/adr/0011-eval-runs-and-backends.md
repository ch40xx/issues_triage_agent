# 0011 — Eval runs: resumable rows, and a subagent backend instead of the local GPU

**Status:** accepted (M3). Partly supersedes ADR 0002 for evals.

## Context
By the end of M3 one dev eval took 20+ minutes of full GPU load (qwen3.5:9b via Ollama; iteration 3's
`duration_s` is 1,240), and the machine was overheating. The runner made that worse in three ways:
- **Silent and all-or-nothing.** Nothing printed until the end, and results were written only at the end.
  Two runs stopped part-way left nothing behind. Because a late crash lost the whole run,
  every change needed a 3-issue smoke run first.
- **Work thrown away.** The 135 duplicate pairs ran the whole graph; their classify and missing-info
  answers were never scored.
- **Work repeated.** Iterations 2 and 3 changed only the confirm step, yet re-ran classify and missing-info on
  all 160 label issues and got identical answers (160/160).

## Decision
- **Rows are checkpointed.** `run_eval` appends each finished row to
  `evals/results/.partial/<run>/{labels,pairs}.jsonl` (gitignored), prints progress to stderr from the first
  row, and writes the results file at the end as before. `--resume <dir>` finishes a stopped run with the
  arguments saved in its `run.json`, and refuses if the prompts changed since it started. A row torn by a hard
  kill is ignored and runs again. The separate smoke run is retired: a broken row shape now fails on row 1.
- **Pairs run a dups-only graph** (`build_graph(dups_only=True)`): `find_duplicates → confirm_duplicate → finalize`.
- **`LLM_BACKEND` selects where answers come from** (`make eval-dev BACKEND=...`):
  - `local` (default): the OpenAI-compatible server at `LLM_BASE_URL`, i.e. Ollama. A hosted API is the same
    path with another URL, key and model; it's the plan for shipping (M7), not wired or priced yet.
  - `subagent` (evals only): Claude Code subagents stand in for the model. Each request is keyed by a hash of
    its messages and response format (`llm/answers.py`). A miss is queued and comes back `pending`; the graph
    carries on, so one pass queues every request that doesn't depend on another answer (classify and every
    confirm candidate; missing-info follows in a second round). Pending issues stay out of the checkpoint, and
    the run exits 3 with the next steps: `answers export` writes shuffled batch files plus the stand-in
    model's instructions (versioned in code), subagents write one JSON answer per request, `answers import
    --source subagent:<model>` stores them, and `--resume` continues. Answers are validated by the same
    pydantic schemas as any model reply, so a malformed answer is a parse failure, not an import error.
- Results meta records `llm_backend`, the answering model(s) read from the rows, and `latency_measured`.

## Consequences
- **A different model is under test.** Subagent runs measure Claude (Haiku so far), not qwen3.5:9b. They are
  not comparable with the earlier qwen results; the baseline has to be re-run on the same backend before any
  agent-vs-baseline claim (M5). This reverses the kickoff "one local model" choice for evals only; the live
  service still runs on `local`.
- **No per-call usage.** Tokens are estimated from characters (so the run budget still works) and latency
  isn't measured; the latency and cost columns of a subagent run are not results.
- **Answers aren't fully independent calls.** One subagent answers ~40 requests in one context. Batches are
  shuffled so an issue's candidates rarely sit side by side, and the instructions say to judge each line on
  its own, but it's weaker than one API call per request. Both models may also remember public pytest issues.
- **Cost moves from GPU heat to Claude plan usage**, roughly in proportion to the number of requests: a full
  k = 10 dev run queued 3,090 requests (78 batches of 40). Stored answers are reused by any later run that
  sends the same request.
- Rows now keep each call's `model`, so mixed or replayed runs stay traceable.
