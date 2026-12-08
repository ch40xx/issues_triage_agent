# 0006 — Missing-info labels from Claude, checked by a human audit

**Status:** accepted (M1). Replaces the "hand-labelled by the maintainer" part of ADR 0004 and ADR 0005.

## Context
Missing-info ground truth was going to be about 74 hand labels (every holdout bug plus 30 dev bugs). The rubric
is a mechanical three-point check (reproduction, observed behaviour, versions), so a strong model can apply it.
Labelling by hand would take about an hour per pass and would be repeated whenever the split changes.

## Decision
- A Claude subagent (`claude-opus-5-5`) labels the queue. It sees exactly what a human labeller sees: the title
  and cleaned body, exported by `label_missing --export`. It has no access to the store, the results files, the
  baseline's predictions, or GitHub. Each label carries a short reason.
- Every label records who made it (`source`). Where both exist for an issue, a human label takes priority over a
  model label.
- **Audit:** a fixed random sample of 20 holdout bugs (seed 0) is labelled blind by a human
  (`make label-audit`). Results files report human-vs-model agreement, with the issue numbers where they
  disagree.
- The labelling model is a different and much larger model than the one being evaluated (`qwen3.5:9b`), so the
  baseline isn't graded by itself.

## Consequences
- The missing-info metric means "agreement with rubric labels from Claude, spot-checked by a human". It does not
  mean "agreement with maintainer judgment", and it should be described that way.
- If the audit agreement is low, the model labels aren't usable. The fix is then to correct the rubric or
  hand-label more, not to report the metric anyway.
- The eval reports how many labels came from each source.
