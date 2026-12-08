# 0008 — Triage graph shape: a small DAG, code where a rule works, explicit hand-off

**Status:** accepted (M2)

## Context
The single-prompt baseline confuses `other` with `bug` and rarely flags missing info. M2 needs an agent that
improves on that, with explicit stop conditions and a step limit (CLAUDE.md), and whose structure can be
explained.

## Decision
```
START → prepare → classify ─┬─(parse failed, retry left)→ classify
                            ├─(bug)→ check_version → check_missing_info → finalize → END
                            └─(otherwise)──────────────────────────────→ finalize → END
```
- **Mostly a DAG, not an agent loop.** The only cycle is one bounded classify retry. A small local model does
  better with a fixed sequence of narrow questions than with deciding its own next step.
- **One judgement per LLM node.** `classify` returns `{label, needs_human}`. `check_missing_info` returns
  `{has_repro, has_observed_behaviour}`. Both use structured output validated by pydantic.
- **Code where a rule works.** Criterion 3 of the rubric (pytest version) is a regex in
  `triage_agent/versions.py`. On the 74 labelled bugs it disagrees with the Claude labeller on 4:
  - two reports about pytest's own dev checkout or a pinned commit (a documented gap);
  - one report that only says "On 8.0.0", with no "pytest" next to it;
  - #12849, where the version sits in `pip list` output past the 4,000-character cut the labeller was shown.
    Here the regex is right, because it reads the full body. The labels have a truncation blind spot.
- **Missing info runs only for predicted bugs,** so non-bugs cost one LLM call.
- **An explicit hand-off.** The issue goes to a human when the classifier says `needs_human`, when classify fails
  to parse twice, when the missing-info output is invalid, or when the step limit (`recursion_limit=12`; the
  longest legal path is 6) raises `GraphRecursionError`. In evals a human route scores as wrong, and the
  routing rate is reported separately.
- **Per-node usage.** Each LLM node appends a usage record through an `operator.add` reducer, so results split
  tokens and latency by node.
- **Single-agent.** Nothing here needs a second agent. Every step is either deterministic or a single
  classification.

## Consequences
- An issue predicted as a bug costs about two LLM calls, against one for the baseline. The extra cost is
  reported next to the quality gain in every results file.
- The step limit and the human route mean that no single issue can crash or hang an eval run.
- The regex can't see "pytest's own dev checkout"; those reports count as missing a version.
