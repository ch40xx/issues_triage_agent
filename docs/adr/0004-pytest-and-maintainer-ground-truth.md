# 0004 — pytest as the source repo; only maintainer-applied labels are ground truth

**Status:** accepted (M1)

## Context
The roadmap used maintainer labels as a free answer key. Before choosing a repo, I sampled the 300 most
recently created closed issues in pytest, poetry, black and pydantic, and checked the timeline events to see who
applied each type label. In poetry, black and pydantic, the label almost always comes from the issue template
the reporter picked. The template's headings are also in the body, so predicting that label is trivial and
leaks the answer. In pytest, maintainers apply the type label after the issue is opened. Only about a quarter of
issues get one, and the label set is fine-grained.

## Decision
- Use one repo: `pytest-dev/pytest`.
- An issue counts toward the label eval only if:
  - it is closed;
  - it was filed by someone outside the project (`author_association` not OWNER/MEMBER/COLLABORATOR);
  - its type info (a `type: *` label still on the issue, or a GitHub issue type) was applied by a human other
    than the author, according to the timeline.
- pytest's labels map to four classes `bug / feature / docs / other` in `evals/label_map.toml`.
  - Aspect labels such as `deprecation` and `infrastructure` are ignored when a primary class is present, and
    count as `other` when they're the only type info.
  - Issues whose labels point to different classes are left out and counted.
- Missing-info is judged only for bugs, and the ground truth is the maintainer's own hand labels, made against a
  three-point rubric before any model output on the holdout exists.

## Consequences
- The ground truth reflects a maintainer's triage decision, not the reporter's choice of form.
- Labelled issues are scarce, so the fetch goes back several years. Labelling habits may have drifted over that
  time; the date range is recorded in `evals/results/dataset-*.json`.
- Each candidate issue costs one timeline API call. That's acceptable with a token.
- `other` is a mixed bag (questions plus maintenance work). It stays as a class because at triage time the model
  needs a "none of the above" answer.
