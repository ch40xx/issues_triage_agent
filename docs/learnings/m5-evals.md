# M5 — Evals: agent vs baseline on the holdout

## What was new
- **Seeded sampling.** `seed` is a supported field on Ollama's OpenAI-compatible `/v1/chat/completions`.
  `LLM_SEED` sets it per call through `Settings`, so no call site changed. A live check at temperature 0.8
  gave the same fruit list for seed 1 every time and a different one for seed 2.
- **Paired bootstrap on a difference.** Resample the 100 issues; on each resample, compute agent F1 minus
  baseline F1 on the *same* issues. Both systems share each draw, so "which issues happened to be easy"
  cancels out. The CI is on the gap itself, not two separate CIs that overlap.
- **Pre-registered decision rule.** The adoption threshold for thinking-on-confirm was written in `brain/`
  (with a timestamp) and in the plan before either dev run. It mattered: thinking *did* halve the
  false-duplicate rate, and without a rule written in advance, "it's more precise" would have been an easy
  story to tell afterwards.
- **A GPU guard with hysteresis.** Pausing at 80 °C and resuming at 70 °C keeps the guard from flapping at one
  threshold. It checks between rows, so a model call is never cut off.

## What broke or surprised
- **The guard was blind for a whole run.** This driver prints `temperature.gpu` as `46.24`; the parser
  accepted only whole numbers and returned `None`, which the guard reads as "unknown, carry on". The tests
  used integers, so they passed. Fixed with a float parse, a test with the real output, and a startup warning
  when no temperature can be read. A sensor with a fail-open default needs a check that it reads anything at
  all.
- **The machine was swapping, not running the model on the CPU.** The user saw CPU load and suspected Ollama
  wasn't using the GPU. `ollama ps` said `100% GPU`, and `nvidia-smi` showed 95% utilisation at ~160 W. The CPU
  load was `kswapd0` (up to 87% of a core) with 13 GiB in swap; closing Firefox fixed it. Ollama's runner
  (`llama-server`) uses about one core per request anyway.
- **Thinking on confirm cost ~9× the latency and lost recall.** p50 7.8 s per confirm call against 0.85 s, 17
  budget stops in 160 runs (a stop hides the label), and 26 calls that thought through all 2,048 tokens and
  returned nothing. The dev run took about 2 h instead of the ~1 h I estimated.
- **Seeded passes in one session gave identical outputs,** (only latency differed) so "3 passes, report the spread" measured nothing.
  The noise is between sessions: the same prompt and weights nine hours apart flipped 2 of 100 labels.
- **The draft export missed half the duplicate originals.** Candidates come from the 6.5k-issue `corpus`
  table, but the export looked them up in `issues` (the 260 eval issues). The scorer flagged it ("no text for
  the named original") instead of guessing. 5 of the 6 rescored drafts turned out to be correct links.
- **The label ceiling is in the ground truth.** Most of the 36 label errors are issues that read as one type
  and were *resolved* as another: a "bug" that was really a usage question, a feature request fixed with docs.
  Both systems make the same mistakes on 90 of 100 issues.

## Numbers
Only in `evals/results/m5-holdout.md`, `m5-failures.md` and ADR 0013.
