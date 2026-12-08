# M1 — Data and baseline

## What was new
- **GitHub REST pagination:** follow the `Link: <...>; rel="next"` header. The issues endpoint also returns PRs,
  and pytest has many, so most pages are PRs that get skipped.
- **Rate limits:** a 403/429 with `x-ratelimit-remaining: 0` means sleep until `x-ratelimit-reset`;
  `retry-after` takes priority. A 403 *without* those headers is a real permission error and must not be retried.
- **GraphQL** for one field REST doesn't expose (`Issue.duplicateOf`). It's a POST, but a query is read-only.
- **`httpx.MockTransport`:** pagination and rate-limit handling are tested with fake responses and an injected
  `sleep`/`clock`, so the tests never wait or touch the network.
- **sqlite3 upserts** (`ON CONFLICT DO UPDATE`) plus a "timeline already fetched" table make the fetch safe to
  re-run and to resume.
- **Structured output:** `response_format={"type": "json_schema", ...}` works on Ollama's `/v1`. pydantic
  validates the reply, and a failure becomes `PARSE_FAIL` instead of an exception.
- **Macro-F1 and bootstrap CIs** in plain Python. Four metrics didn't justify adding sklearn as a dependency.
- **PEP 695 generics:** `def chat_structured[T: BaseModel](..., schema: type[T]) -> T | None` replaces the
  older `TypeVar` boilerplate (Python 3.12+).

## What broke or surprised
- **Template labels look like ground truth but aren't.** In three of the four candidate repos the type label
  came from the issue template the reporter picked, so a model could "predict" it from the template headings in
  the body. Checking who applied the label (timeline `labeled` events) before choosing a repo saved the evals.
- **REST doesn't name a duplicate's original.** It has `state_reason: duplicate` but no link. GraphQL
  `duplicateOf` fills that in sometimes; otherwise a "duplicate of #N" comment does, and otherwise the original
  stays unknown.
- **Issue-type timeline events** (`issue_type_added`) record who set the type but not the type's name. The
  current `issue.type` supplies the name, and the event supplies who set it.
- **The first rubric was stricter than the maintainers.** Human and Claude agreed on 11 of 17 under v1, mostly
  over Python versions that pytest's own bug template never asks for. Rubric v2 follows the template, and labels
  are stored per rubric version so old labels can't mix in silently.
- **A gate needs an explicit way out.** The audit gate demanded a label for every sampled issue, so a skip
  ("can't judge") blocked `make eval` forever. Skips are now recorded and count as handled.
- **A dirty-tree flag is too blunt.** An unrelated deleted file marked every run `dirty`. Results now list the
  uncommitted files, so a reader can see whether any code changed.
- **0.0 precision isn't always a bug.** On the holdout, the baseline flagged missing info on only 1 of 44 bugs,
  and that one was wrong. The metric was right; the model almost never says "missing".
