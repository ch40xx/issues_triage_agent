# 0014 — MCP server: read-only tools over the issue store, no answer key, no approve tool

**Status:** accepted (M6)

## Context
The roadmap asks for one small MCP server (FastMCP) over the issue store, usable from Claude Code. The
kickoff cut "agent-via-MCP": the LangGraph agent keeps calling its retrievers in-process, so the server is
for a person working in Claude Code (search, read, find related issues) and nothing in the eval path uses it.
Two facts shape it: issue text is written by the public, and the same database holds the eval's answer key.

## Decision
- **Library: `fastmcp`** (`src/triage_agent/mcp_server.py`), stdio transport, registered for Claude Code in
  the project's `.mcp.json`. Rejected: the official `mcp` SDK's server class. It works, but it was renamed in
  its v2 and fastmcp has the in-memory test client this project tests with.
- **Three tools, all read-only:** `search_issues` (BM25 over `corpus_fts`), `get_issue` (title + body, capped at
  4,000 chars), `find_similar` (embeddings, by issue number or free text, k ≤ 20).
- **Read-only is enforced, not hinted.** Every connection opens with `file:…?mode=ro`, so SQLite refuses
  writes. The `readOnlyHint` annotation only tells the client what to expect. Tests hash the issue store
  before and after the issue tools, and compare the checkpoint db's contents around the review tools. The
  URI comes from `Path.as_uri()`: a raw `?` or `#` in the path would start the URI's query and silently
  open another file (found in review).
- **Errors:** tool errors (`ToolError`) say what's wrong and what to run; anything unexpected is masked
  (`mask_error_details=True`), so raw SQLite text and paths don't reach the model.
- **No ground truth in any result.** `get_issue` returns no labels, issue type, `state_reason` or
  duplicate mark (the first draft of the plan returned `duplicate_of` and `state_reason`). Reason: evals on
  `LLM_BACKEND=subagent` are answered by Claude Code subagents, and a subagent with no `tools` field
  inherits every tool of the session, MCP servers included. A stand-in model that can call
  `get_issue(12345)` and see "closed as duplicate of #N" would score itself.
  - The same reasoning covered a gap that predates this server: a general-purpose subagent also has Bash,
    so it could `sqlite3` the store. Eval batches now go to `.claude/agents/eval-answerer.md`, which has
    only Read and Write. **This is partial.** Read isn't limited to certain paths, and the committed
    `evals/results/*.json` hold gold labels next to each prediction, so keeping away from them relies on the
    agent's instructions. Enforcing it (a path-scoped deny rule, or answering from a folder that holds only
    the queue) is open; a blanket deny would also block the main session from reading results.
  - The review tools return the agent's own proposal, whose `duplicate_of` is the agent's suggestion, not
    the duplicate ground truth.
- **`find_similar(number)` uses the issue's stored document vector**, so it makes no embedding call and needs
  no GPU. Rejected: re-embedding the issue with the query prefix, which matches the agent's search exactly but
  wakes Ollama on every call. Consequence: the same index as the agent, but a different query vector, so the
  ranking can differ a little from what the agent saw for that issue.
- **Looks back by default.** `find_similar(number)` searches only issues opened earlier (`earlier_only=True`),
  the same filter as the agent's duplicate search. Free text has no date to filter on.
- **Free text falls back to BM25** when the embedding call fails; the result's `retriever` field says which ran.
- **Experimental review queue behind `TRIAGE_MCP_REVIEW=1`:** `list_pending_runs` and `get_run`, read from
  the runs table and the checkpoint db through the same `graph/runs.py` view the HTTP API uses. A missing
  or empty checkpoint db (no tables yet) is an empty queue: the saver would create its tables first, which
  a read-only connection refuses.
- **No approve or reject tool.** The gate exists so that a person decides. An LLM client holding an approve tool would
  turn "a human approves every write" into "a model approves every write", and an issue body could ask it to.
- **Untrusted text.** Every result carries text an issue author controls into the calling model's context.
  The server's instructions say so, and read-only tools bound the damage: an injection can mislead a read,
  never cause a write.

## Consequences
- The server never shows ground truth, so a maintainer can't use it to read labels either. That's acceptable:
  GitHub shows them.
- A missing embedding index breaks only `find_similar` (a tool error that says to run `make index`); a missing
  checkpoint file is an empty queue.
- Nothing measures the server's retrieval quality separately. It reuses the M3 retrievers, whose numbers are
  in `evals/results/`.
