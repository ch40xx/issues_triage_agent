# PRD — M4: human in the loop

**Status:** implemented on `milestone-4-human-in-loop`
**Milestone:** M4 (follows M3 duplicates + budget; M5 evaluates agent vs baseline on the holdout)

## Problem
After M3 the agent proposes a label, a missing-info flag and a possible duplicate, but nothing happens with
them. A maintainer has to read the proposal, write a reply and apply the label by hand. The project's rule is
that a person approves every write, so the agent needs a step where it stops, shows what it wants to do, and
then does exactly what was approved: once, even if the server restarts or a request is sent twice.

## Users
- **Maintainer (primary).** Wants a short proposal per issue, a ready reply they can send or edit, and a way to
  approve or override each part. Has no fixed time to answer, so a proposal may wait for days.
- **Interviewer reading the repo (secondary).** Wants to see interrupt/resume, checkpointing and idempotent side
  effects done properly, with tests that show restart and crash behaviour.

## Goals
1. Draft a reply only when there is something to ask for or point to: a bug missing info, or a confirmed
   duplicate. Code writes the reply, and the model adds at most one sentence.
2. Pause every served run for review; the pause survives an API restart.
3. Let the reviewer approve, reject or replace the label, and approve, reject or edit the comment.
4. Apply each approved action at most once; record what was edited and what the agent had proposed.
5. Keep evals free of the gate, with the draft's tokens reported per node.

## Non-goals
- Writing to GitHub (the actions table is the end of the line; a sandbox repo could come later).
- Closing issues as duplicates.
- A UI: curl and FastAPI's `/docs` page are enough.
- Scoring draft quality: that happens in M5.

## Interface
`POST /triage {number}` or `{title, body}` · `GET /runs?status=pending` · `GET /runs/{id}` ·
`POST /runs/{id}/decision {label, comment}`. See the README for a curl walk-through and
[ADR 0012](adr/0012-human-gate.md) for the decisions.

## Acceptance
- Unit tests (no network): the draft templates and guards; restart at review with a new connection and a new
  graph; apply once, with a second resume writing nothing; an edited comment keeps the draft; reject writes
  nothing; a crash after classify resumes without calling classify again; the API flow and its 404, 409, 422
  and 503 cases.
- A manual run on local Ollama: stop the server while a run is pending, restart, approve with an edit, re-send
  the decision (409, no new rows). Read about 10 real drafts.
