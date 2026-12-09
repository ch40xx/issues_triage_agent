# 0013 — M5 eval protocol: seeded passes on local qwen, GPU guard, frozen config, scored drafts

**Status:** accepted (M5)

## Context
M5 answers the project's headline question: does the agent beat one prompt on the temporal holdout by enough
to pay for its extra calls? Four things stood in the way:
- **Backends.** ADR 0011 moved evals to Claude subagents to spare the GPU, but those runs measure Claude, not
  `qwen3.5:9b`, and carry no real latency or token counts. The existing holdout baseline ran on qwen.
- **Repeatability.** Ollama at temperature 0 isn't repeatable across sessions (#11346 flipped between `bug`
  and `docs`), so one pass per system can't separate a real difference from run-to-run noise.
- **Heat.** M3's 20-minute dev runs overheated the machine (ADR 0011).
- **Drafts.** M4 added a drafted reply with no quality measure.

## Decision
- **Local qwen for both systems** (user's choice, M5 planning). Latency and tokens are real; cost is
  reported as tokens, model-seconds and GPU-seconds. No dollars: local runs are unpriced.
- **Three seeded passes per system** (`--seed 1/2/3`, i.e. `LLM_SEED`, sent as the request's `seed`).
  A seed fixes the sampler's draws, but not GPU batching or float order, so passes can still differ. The
  report gives each metric as the mean with its min–max range, plus the share of issues that got the same
  label in all three passes. Agent and baseline passes are paired by seed. The agent − baseline macro-F1 gap
  gets a paired bootstrap CI per pass: resampling issues, not systems, removes the noise of which issues
  happen to be easy.
- **GPU guard** (`evals/gpu_guard.py`). Before each row, it reads `nvidia-smi`. At ≥ 80 °C it waits until
  ≤ 70 °C; the gap is hysteresis, so the guard doesn't flap at one threshold. Pauses and the peak
  temperature go into meta. A row is never interrupted mid-call.
- **The old unseeded baseline pass** (`baseline-holdout-20261208T101026.json`) stays as history and is left
  out of the comparison: it predates the seed and the current code.
- **Config is frozen on dev before the holdout runs.** One experiment, thinking on `confirm_duplicate`, ran
  on dev under a rule written before the runs (adopt only if the false-duplicate rate drops by ≥ 0.05, recall
  drops by ≤ 0.03, and budget stops stay ≤ 2%). The outcome is recorded below. Every other idea (reason
  field before the label, k = 10, 3-sample agreement) waits; the holdout is run once.
- **The baseline has no duplicate step.** On the holdout pairs, the agent's duplicate numbers are set
  against retrieval alone (`evals.retrieval --split holdout`, no LLM): proposing the top hit every time has
  recall = hit@1 and flags every negative.
- **Drafts are scored like missing-info labels (ADR 0006).** Rubric v1 (`evals/draft_score.py`) has four
  criteria on the whole comment: *warranted* (the info asked for is really missing / the named original is
  really the same problem), *accurate*, *ask_adds_value* (the model's sentence; empty when there isn't one),
  and *sendable*. A Claude subagent scores every pass-1 holdout draft. A human blind-scores a fixed sample
  of 10, and per-criterion agreement is reported. Scores live in `draft_scores`, keyed by results file,
  issue, scorer and rubric version.

## Experiment outcome: thinking on confirm
Two dev runs, seed 1, same prompts: `agent-dev-20261208T170153.json` (off) and
`agent-dev-20261208T171939.json` (on).

| | off | on | rule |
|---|---|---|---|
| false-duplicate rate | 0.190 | 0.101 | drop ≥ 0.05: met |
| duplicate recall | 0.311 | 0.207 | drop ≤ 0.03: **failed** |
| budget stops (of 160) | 0 | 17 | ≤ 3: **failed** |
| confirm latency p50 | 0.85 s | 7.8 s | not in the rule |

**Thinking stays off.** Thinking makes the judge more cautious overall, not more accurate: it drops real
duplicates about as often as false ones. Its reasoning tokens push runs over the 10k budget, and a budget
stop hides the label (macro-F1 0.69 → 0.65 on the same issues). On 26 calls it used all 2,048 tokens
thinking and returned nothing. Frozen agent config for the holdout: thinking off, k = 3, τ = 0, budget 10k.

## Finding: seeded passes in one session are identical
The 3 seeded passes per system ran back to back in one Ollama session and gave identical outputs: every label,
missing-info flag and duplicate decision matched. Only latency moved, by about 1%. So within a session, a seed
makes qwen fully repeatable, and the min–max columns in `m5-holdout.md` show no spread. That doesn't measure
run-to-run noise.

Cross-session noise is real, though. The old unseeded baseline pass (`baseline-holdout-20261208T101026.json`)
used the same prompt hash and model digest as the new seed-1 pass, nine hours earlier, and 2 of 100 labels
differ (#13957, #13512), both right in the old pass. Macro-F1 is 0.56 there and 0.54 here. A label gap under
about ±0.02 between two systems is inside that noise. The user chose to record this instead of running
3 more passes with Ollama restarted in between; that run is an open question.

## Consequences
- Each holdout pass costs GPU time; the guard trades wall-clock time for temperature.
- The paired bootstrap CI is the uncertainty to read. The 3-pass spread came out at zero (see the finding
  above), so it doesn't cover cross-session noise.
- Draft quality rests on 10 human scores. Agreement with the model scorer was low (warranted 0.60,
  accurate 0.80, sendable 0.50; the human said yes to every criterion on all 10), so the model's rate over all 24 drafts is
  reported but not relied on.
- Subagent-backend numbers from M3 aren't comparable with these, and the report refuses to mix backends or
  model digests.
