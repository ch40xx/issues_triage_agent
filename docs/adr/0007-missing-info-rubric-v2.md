# 0007 — Missing-info rubric v2: pytest version only, reproduction must be attemptable

**Status:** accepted (M1). Replaces the rubric in ADR 0004 and ADR 0005.

## Context
In the first audit, the human and the Claude labeller agreed on only 11 of 17 holdout bugs under rubric v1. That
rubric required a fully runnable reproduction plus both the pytest and the Python version. Most disagreements
were reports with no Python version, or with a command but without the test file contents. The Claude
labeller called those "missing" and the human called them "complete". pytest's own bug template asks for a
description, `pip list` output, pytest and OS versions, and "a minimal example if possible". It never asks for
the Python version. Rubric v1 was stricter than the maintainers themselves.

## Decision
A bug report is missing info if it lacks any of:
1. a reproduction a maintainer could attempt without asking: code, a command plus a described project layout,
   or an external repo with steps to run;
2. the observed behaviour;
3. the pytest version, whether stated, in `pip list` output, or in a session header.

Python and OS versions are not required. The text lives in `triage_agent/rubric.py`, and the human labeller,
the model labeller and the baseline prompt all use that one definition.

Labels are stored per rubric version. Labels made under v1 stay in the database tagged `v1` and don't count
toward v2. The audit is redone under v2. A skip ("can't judge") is now recorded, so it no longer blocks the audit.

## Consequences
- The metric matches what pytest maintainers actually ask for, which is easier to defend.
- The baseline prompt changed, so the dev baseline is re-run and a new prompt hash is recorded.
- The human audit has to be redone under v2 (19–20 issues). The v1 human labels aren't reused: they were made
  while reading the v1 rubric.
