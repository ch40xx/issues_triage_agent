# 0003 — Thinking off by default

**Status:** accepted (M0)

## Context
`qwen3.5:9b` writes hidden reasoning before its answer by default on Ollama's OpenAI-compatible endpoint
(`/v1`). In a manual probe with a small `max_tokens`, the whole budget went to reasoning and `content` came
back empty with `finish_reason: "length"`. Ollama's native `think: false` field is ignored on `/v1`;
`reasoning_effort: "none"` turns thinking off.

## Decision
`chat()` takes `thinking: bool = False`. When it's false, the client sends `reasoning_effort="none"`. A graph
step opts in to thinking only if the M5 evals show that step improves enough to justify the extra tokens and
latency.

## Consequences
- Token budgets and latency reflect the answer, not hidden scratch work.
- Each call logs `reasoning_chars`, because Ollama doesn't report reasoning tokens separately.
- An empty answer cut off by `max_tokens` logs an `llm_empty_truncated` warning instead of failing silently.
- `make smoke` checks against a live model that a thinking-off call returns text with no reasoning.
