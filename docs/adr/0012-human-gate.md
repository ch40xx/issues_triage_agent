# 0012 — Human gate: drafted reply, pause at review, per-action decisions, idempotent apply

**Status:** accepted (M4)

## Context
M3 ends with a proposal (label, missing info, a possible duplicate) that nobody can act on. The project rule is
that a maintainer approves every write, and writes go to a local table, never to GitHub. M4 adds the reply
draft, the pause for a reviewer, and the apply step. The pause has to survive an API restart, and no write may
happen twice.

## Decision
- **Actions: label + comment.** No close: the agent's false-duplicate rate on dev is too high for that
  (`agent-dev-20261208T142339.json`). A duplicate appears in the comment as "possibly a duplicate of #N".
- **Comment = code template + at most one model sentence.** Code decides whether to comment at all (a bug
  missing info, or a confirmed duplicate), lists the missing rubric items (pytest version from the regex check;
  reproduction / observed behaviour from the missing-info node), and writes the duplicate line. The model writes
  one sentence that makes the missing-info ask specific to the report (`DraftAsk {ask}`).
  - Code guards the sentence against anything GitHub would render as a link, an image, hidden text or a ping:
    at most 300 characters; no URL (any `scheme://`, or `mailto:`, `javascript:`, `data:`, `file:`, `tel:`), protocol-relative `//host`, `host.tld/path` or markdown
    link; no HTML tag or `<!-- comment -->`; no @mention; no `GH-N` or `owner/repo#N`; no `#N` other than
    the proposed duplicate. File names (`pytest.ini`, `tests/test_x.py`) and inline code pass. These rules
    came from black-box testing against this ADR: the first version matched only `http(s)://`, `www.` and
    `](`, and missed `<img src=//…>`, `GH-123` and `pytest-dev/pytest#123`.
  - A sentence that fails a guard, an unparseable reply, a model error on that call, or a run already over
    its token budget leaves the template on its own. The template alone is a complete reply, so these cases
    drop the sentence and do not stop the run. (A model error used to make the whole run `incomplete`.)
  - The duplicate's shared detail is quoted only if it really occurs in the new issue (`text.quoted_in`). On a
    real draft the model had taken the detail from the candidate instead. It goes inside a code span, which
    keeps links and mentions inert. Backticks around the detail are stripped first; a detail with a backtick
    left inside (which would end the span) is left out.
  - **Changed after the first real draft:** a duplicate-only comment makes no model call. The template already
    asks how the issue differs, and the model's sentence only repeated that question.
- **Gate only in the served graph.** `build_graph(review=True)` adds `human_review` and `apply_actions`. Evals
  build the graph without them: an eval run has no reviewer. The draft node runs in both, so its cost shows up
  per node (`draft_reply`) in eval reports. Its quality gets a scored rubric in M5.
- **`human_review` does nothing before `interrupt()`.** On resume, LangGraph re-runs the interrupted node from
  its first line, so anything above the call would run twice. The writes live in their own node for the same
  reason.
- **Per-action decision.** `label`: `approve` | `reject` | a class name (replace). `comment`: `approve` |
  `reject` | `{text}` (edit). Both are required. An edited value is stored with `source='edited'` and the
  agent's version in `draft`. A human-routed run proposes no label and shows its reason, and the reviewer may
  supply a label. Approving something that was not proposed is a 422. An edit is kept apart from a choice,
  so `{"text": "reject"}` stores that word as the comment instead of rejecting it.
- **Idempotency key = sha256(issue, action, payload), UNIQUE**, written with `INSERT OR IGNORE`. Because the
  key covers content and not the run, two runs on one issue that approve the same label write one row, and
  an apply that runs twice writes nothing new (`duplicate_ignored`). A run on pasted text has no issue number,
  so its key uses the run id instead.
- **Checkpoints in their own SQLite file** (`CHECKPOINT_DB`, default `data/checkpoints.sqlite`), with
  `thread_id = run_id`. A small `runs` table in `data/triage.sqlite` lists the runs. Each run's status is read
  from its checkpoint rather than stored twice: pending (an interrupt is waiting), done, or incomplete (stopped
  part-way, for example because the model server died).
- **No timeout.** `GET /runs?status=pending` lists the queue, oldest first.
- **One run at a time.** A lock serialises graph runs, since there is one local model on one GPU. It is held
  from the "is it pending?" check through the resume, so two decisions on one run can't both apply. A second
  decision gets a 409.
- **The subagent backend can't serve requests** (its answers arrive in batches): `POST /triage` returns 503.

## Consequences
- The API needs `data/triage.sqlite` for issue lookup and the actions table. The service is built on the first
  request, not at startup: `/health` answers even when the data directory is missing or unwritable (the Docker
  image's user can't create `/app/data`; a volume arrives with Compose in M7), and other endpoints return 503
  with the reason. Without built embeddings it runs with duplicate search off and logs why.
- An incomplete run can be continued only in code (`graph.invoke(None, config)`); there is no retry endpoint yet.
- Adding the draft prompt changes the agent's `prompt_sha256`, so eval runs started before M4 can't be resumed
  on M4 code (`run_eval --resume` refuses on purpose).
- The actions table is a log of distinct approved writes, not the issue's current state: if one run approves
  `bug`, a later one `docs`, and a third `bug` again, the third is `duplicate_ignored`. A sandbox writer that
  needs current state would read the newest row per issue and action, or the key would gain the run id.
- `duplicate_ignored` also covers a row that the same run's own earlier, crashed apply attempt wrote; the
  status says "already there", not "written by someone else".
- The comment template is English text in code. Changing its wording needs no prompt change, and it doesn't
  change `prompt_sha256` either.
