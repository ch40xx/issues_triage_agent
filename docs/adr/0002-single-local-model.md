# 0002 — One local model for every step

**Status:** accepted (kickoff); for evals, partly superseded by ADR 0011 (subagent backend, M3)

## Context
The roadmap routed classification to `qwen3.5:9b` and drafting to `gpt-oss:20b`. The two together need more
VRAM than the 16 GB GPU has, so Ollama would unload one and load the other for every issue. `gpt-oss:20b` alone
also leaves little room for context.

## Decision
Use `qwen3.5:9b` for every LLM step in Project 1. The model is set by `LLM_MODEL`, so a hosted model or a second
local model can be tried later as a measured experiment in the M5 evals.

## Consequences
- No model swaps inside a run, so latency stays predictable.
- Draft quality may be lower than a larger model would give. Drafts aren't scored by an automatic metric, so
  this is judged by hand-reviewing drafts.
- Routing becomes an eval question rather than a default.
