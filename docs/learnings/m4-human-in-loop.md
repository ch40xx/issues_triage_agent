# M4 — Human in the loop

## What was new
- **`interrupt()` + `Command(resume=...)`:** a node calls `interrupt(value)`, the graph saves its state and
  returns `value` to the caller under `__interrupt__`. Later, `graph.invoke(Command(resume=answer), config)`
  continues, and this time the same `interrupt(...)` call returns `answer`.
- **The interrupted node re-runs from the top.** LangGraph doesn't continue inside a function: on resume it
  calls `human_review` again. A probe showed it plainly: the node's body ran twice. So nothing with an effect
  goes above `interrupt()`, and the writes get their own node.
- **Checkpointer + `thread_id`:** `compile(checkpointer=SqliteSaver(conn))` saves state after every step under
  `config["configurable"]["thread_id"]`. A new process with a new connection to the same file picks the run
  up. `get_state(config)` gives `.values`, `.next` (nodes still to run) and `.interrupts` (questions still
  waiting). `invoke(None, config)` after a crash continues from the last finished node.
- **Facts from the probe** (`langgraph` 1.2): resuming a finished thread runs nothing and raises no error. An
  unknown `thread_id` gives an empty snapshot (`values={}`, `created_at=None`), not an exception, which is why
  the API keeps a `runs` table to tell "unknown" from "empty". `interrupt()` also takes a `response_schema=`
  that validates the resume value. It isn't used here: the API validates with pydantic first, so it can return
  a 422 instead of failing inside the graph.
- **An idempotency key from content:** `sha256(issue, action, payload)` with a UNIQUE column and
  `INSERT OR IGNORE`. `cursor.rowcount` says whether the row was new, so a repeat is reported as
  `duplicate_ignored` rather than hidden.
- **FastAPI app factory + `Annotated[Service, Depends(get_service)]`:** tests build the app with a fake model
  and tmp databases; the real service is built in `lifespan`, so importing the module (as `test_health` does)
  doesn't need the issue store. Ruff's B008 rule flags `= Depends(...)` used as a default value. `Annotated`
  is FastAPI's own recommended form.
- **SQLite across request threads:** FastAPI runs sync endpoints in a thread pool. The saver's connection is
  shared (`check_same_thread=False`; the saver locks around it). Store connections are opened per request.
  The embedding retriever keeps the corpus in memory and holds no connection.

## What broke or surprised
- **The first real draft repeated itself.** For a duplicate-only comment the model's sentence asked "could you
  confirm if #2234 describes your problem, or explain how this case differs", right above the template's
  "could you say how it differs?". The fix was to make no model call when nothing is missing: the template's
  question is the ask. That also saves a call per duplicate-only issue.
- **The model's "shared detail" isn't always shared.** On #11904 it quoted `PermissionError`, which appears in
  the candidate and not in the new issue. Since the comment is public text, the detail is shown only if
  `quoted_in` finds it in the new issue (the M3 check was recorded, not enforced; here it is enforced).
- **A thin detail still gets through.** #12166's shared detail was `-m`, which is true but tells the reporter
  nothing. A reviewer can edit it; a minimum-length rule is a possible M5 tweak.
- **Test helper bug:** `store.upsert_issue` doesn't commit (its caller does), so the API tests' issue was
  invisible to the next connection, and the first API test run was all 404s.

## Drafts read (10 dev issues, local `qwen3.5:9b`)
Seven got a comment and three none (complete bugs or non-bugs; `other` and `feature` issues are never asked
for repro). The model's sentences were specific where it mattered: they named the reporter's FSDP test,
`AsyncHTTPTestCase` and `caplog`. One (#11904) only restated the template's list. None tripped a guard. These
are notes from reading, not a measured result. The scored rubric is in M5.

## After review and black-box testing
Three subagents checked M4: two black-box testers who read only the spec docs and drove the real API over
HTTP against a stub model they wrote, and a code reviewer. What they caught:
- **Pattern guards miss what the renderer links.** The sentence guard matched `http(s)://` and `www.`, but
  GitHub also renders `<img src=//…>`, `GH-123` and `pytest-dev/pytest#123`, and hides `<!-- -->`. The guard
  is now written against what GitHub renders. The same class of bug: backticks inside a quoted detail ended
  the code span and let a link out.
- **Flattening a type loses meaning.** `{"text": "reject"}` was flattened to the string `"reject"` before the
  choice check, so an edit became a rejection.
- **Startup work makes `/health` depend on the disk.** Building the service in `lifespan` crashed the
  container (`Permission denied: 'data'`, confirmed with `docker run`); now it is built on first use.
- **An optional call shouldn't be able to fail the run.** A model error on the draft sentence made the whole
  run `incomplete`; it now falls back to the template like the other draft failures.
