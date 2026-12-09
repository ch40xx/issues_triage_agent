# M5 failure analysis: agent on the holdout (pass 1)

Source: `agent-holdout-20261208T194321.json` and `baseline-holdout-20261208T193858.json`. The error lists are
`failures_pass1` in `m5-holdout.json`. Counts come from those files. The **categories and explanations are my
reading of the issues (Claude)**, not a measured result. All three passes were identical, so pass 1 stands for
all of them.

## Labels: 36 wrong of 100 (baseline 37)
The agent and baseline give the same label on 90 of 100 issues, and their mistakes are mostly the same.
`classify` is a single prompt, like the baseline, so the graph adds no label signal. The gap is +0.016
macro-F1, with a paired CI of [−0.065, +0.093]: no measurable difference.

| true → agent | n | reading |
|---|---|---|
| other → bug | 8 | `other` is mostly `type: question`. Each report reads as a bug (#13144 "Session level scoped fixture being run twice", #12649 "xfail from inside the test is ignored"); a maintainer later decided it was usage, not a defect. The text as opened doesn't say so. |
| docs → feature / bug | 10 | The fix turned out to be docs, but the report asks for behaviour (#12577 "Mention CI … in `pytest -h`", #13731 "disabling capture in cli doesn't work"). The label is the *resolution*. |
| bug → feature | 6 | Regressions or surprises phrased as requests (#12938 "`-vv` should not override `--durations-min`", #14389 "Exception should be direct cause …"). |
| other | 12 | Scattered; no pattern. |

Most label errors come from ground truth that records how the issue was *resolved*, which the text as opened
doesn't contain. Any system that sees only title and body hits this ceiling, and a better prompt can't fix it.
That supports keeping the "routed to human" outcome, which neither system used on the holdout.

## Missing info: 10 of 17 missed, 2 false flags
- **5 misses happen upstream.** The missing-info check runs only on issues the agent labels `bug`. Of the 17
  bugs that really lack info, the agent labelled 12 as bugs and caught 7 of those; the other 5 (#12544,
  #12938, #13115, #14389 → feature; #13957 → other) never reached the check. Recall is capped by
  classification, by design (decision Q13).
- **3 are known labeller disagreements** (#13770, #13965, #15005): human and Claude labels differed under
  rubric v2 (PROGRESS).
- **2 remaining.** #12849: its version sat past the 4,000-character cut the labeller saw (open question in
  PROGRESS), so the label itself may be wrong. #13910: not examined.

## Duplicates: recall 5 of 32; 13 false proposals on 99 negatives
- **Retrieval is the bottleneck.** The original was among the 3 candidates for only 9 of 32 pairs. The judge
  accepted 5 of those 9 and rejected 4 (#13655, #13700, #15080 said `different` or `related`; #13401 said
  `same` but picked another candidate). Better judging can't raise recall above 9/32.
- **Several "wrong" answers sit in the right duplicate cluster.** #14362 → #14300 and #13669 are the same
  CVE. #14997 → #14971 and #15071 → #14964 are both the 9.1.1 conftest/file-argument regression that #14635
  reports. #13401 → #13235, itself proposed for #13031. Ground truth keeps one original per issue, so these
  count as wrong.
- **Several "false duplicates" look like real, unmarked duplicates**: #14445 → #11115 (walrus re-evaluation
  in asserts), #14079 → #13503 (dict diff order), #13835 → #11874 (Windows tmpdir without USERNAME),
  #12577 → #10690 (CI / BUILD_NUMBER docs), #13235 → #13031. Ground truth comes from maintainer actions
  (ADR 0009), and maintainers don't mark every duplicate. So the false-duplicate rate (0.12) is an upper
  bound, and precision a lower one. I haven't re-scored them: changing ground truth after seeing the answers
  is exactly what the holdout protocol forbids.

## What would move the numbers (not done in M5)
1. Duplicate retrieval: hit@3 is 0.28 on the holdout. A larger k costs one confirm call per extra candidate
   (the k = 10 question), and rank fusion with BM25 was only prototyped.
2. Labels: only a different input (the maintainer's first comment) or the human route would help. Comments
   are excluded from triage input by design.
3. Missing-info: run the check on every issue rather than only predicted bugs, and measure the false flags
   on non-bugs. That changes decision Q13.
