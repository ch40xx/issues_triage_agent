# M6 — MCP server over the issue store

## What was new
- **MCP over stdio.** Claude Code starts the server as a subprocess (from `.mcp.json`) and speaks JSON-RPC
  over its stdin/stdout. Stdout belongs to the protocol, so a single `print` breaks the session. Logs go to
  stderr, and one test starts the real entry point over stdio to catch that.
- **FastMCP.** A tool is a typed function plus a docstring: the type hints become the input schema, the
  docstring becomes the description, and a pydantic return type becomes structured output. `ToolError` is
  the error the calling model sees. Tests use `fastmcp.Client(server)` in memory, which runs the real
  protocol with no subprocess, under `@pytest.mark.anyio` (anyio's pytest plugin was already installed).
- **Annotations are promises; `mode=ro` is enforcement.** `read_only_hint` tells the client a tool doesn't
  write, and nothing checks it. Opening SQLite with `file:…?mode=ro` makes writes fail. `CREATE … IF NOT
  EXISTS` still works on a read-only connection when the table exists, so the retrievers' schema checks
  didn't need changing.
- **Subagents inherit MCP servers.** A Claude Code subagent with no `tools` field gets every tool of the
  session, Bash and MCP included (checked in the Claude Code docs). That turned a convenience server into a
  possible eval leak. See below.

## What broke or surprised
- **The plan leaked the answer key.** Before it was built, `get_issue` was going to return `duplicate_of` and
  `state_reason`. That is the duplicate ground truth, readable by any eval subagent that inherited the
  server. A note from a side agent caught it. The fix has two parts: no ground truth in any result, and an
  `eval-answerer` agent that only has Read and Write. The second part narrows an older gap: the
  general-purpose subagents that answered earlier eval batches had Bash and could have run `sqlite3` on the
  store. Whether any of them did isn't recorded. It only narrows it: the code review pointed out that
  Read can still open `evals/results/*.json`, where gold labels sit next to each prediction. The first
  docs said "no route to the answer key"; they now say what is enforced and what is only instructed.
- **`@mcp.tool` returns a `FunctionTool`, not the function** (fastmcp 4). `find_similar` couldn't call
  `get_issue` directly; both now call a plain helper.
- **fastmcp 4 sits on MCP SDK v2, which renamed the annotation fields** (`readOnlyHint` → `read_only_hint`).
  The old names still work, but they raise a deprecation warning.
- **A byte-hash test of a WAL database is flaky.** The checkpoint file's hash changed between runs even
  though the server never wrote to it. The fixture's open writer connections fold their WAL into the main
  file whenever they get garbage-collected. The test now compares `iterdump()` (the contents) instead.
- **The retriever label was wrong on the stored-vector path.** `find_similar(number)` reported
  `…:search_query`, but no query embedding ran. Found on the live check against the real store; it now
  reports `…:stored`.
- **`uv add fastmcp` took minutes** and added about 850 lock lines: fastmcp brings a CLI, HTTP transports and
  auth along with the server.

## Live check from Claude Code (the user, fresh session)
- `get_issue` and `find_similar` answered from a real session. For #12446 (8.2.0 calls `@property`s during
  unittest collection), the top stored-vector hit was #2234 ("Python properties on test classes are executed
  during test collection"), the issue the agent's confirm step also picked on dev.
- **The scores sit in a narrow band.** The five hits' scores were close together, and the real match beat an
  unrelated issue by a hair. One example, but it agrees with the threshold sweep in ADR 0009
  (`dup-threshold-dev-20261208T152240.json`): raising τ removes real and false duplicates at about the same
  rate. Similarity ranks candidates; it doesn't decide them. That's the confirm step's job.
- **All hits were from 2017–2019, although #12446 is from 2024.** Checked against the agent's own
  query-vector candidates for #12446 in `agent-dev-20261208T170153.json`: #5136, #2234, #6082, from the same
  years. So old neighbours are what the index holds for this issue, not an artefact of the stored vector.
  The two rankings overlap, in a different order. That's one anecdote for the open question in PROGRESS.md,
  not a measurement.

## Review and black-box testing (before the PR)
A Sonnet code reviewer read the diff. A black-box tester got only ADR 0014 and the README, and drove the real
server over stdio against copies of the real databases (about 250 calls; harness in the session's
scratchpad, not the repo). The tester found no spec violation. Together they found:
- **An unescaped sqlite URI.** `f"file:{path}?mode=ro"` opens a different file when the path holds `?` or
  `#`, and fails on `%`. The existence check passed on the real path, so the error was misleading. Now
  `Path.resolve().as_uri()`.
- **An empty checkpoint db broke the review queue.** `SqliteSaver` creates its tables on first use, and a
  read-only connection refuses that. A missing file was handled; an empty one wasn't.
- **Raw internals in errors.** fastmcp passes exception text through by default, e.g. "Python int too large
  to convert to SQLite INTEGER" for issue numbers ≥ 2^63 (black-box). Now numbers are range-checked and
  `mask_error_details=True` masks anything that isn't a `ToolError`.
- **The ground-truth test was too narrow.** It checked known key names on one tool. It now asserts exact
  field sets on every issue tool, with a label and issue type planted in the fixture.
Each new test was checked by restoring the old code: all four fail on it.
