import os
from dataclasses import dataclass

# the one repo this project triages (ADR 0004)
REPO = "pytest-dev/pytest"

# usd per 1M tokens (input, output). local models are free to run; hosted prices get added
# only when a hosted model is actually used, with the source noted next to the entry.
PRICES_PER_1M: dict[str, tuple[float, float]] = {
    "qwen3.5:9b": (0.0, 0.0),
    "gpt-oss:20b": (0.0, 0.0),
    "nomic-embed-text": (0.0, 0.0),
}


# where model answers come from (ADR 0011). "local": the openai-compatible server at
# LLM_BASE_URL (ollama by default; a hosted api is the same path with another url, key and
# model). "subagent": eval-only, answers that Claude Code subagents wrote into the answer store
BACKENDS = ("local", "subagent")


@dataclass(frozen=True)
class Settings:
    llm_backend: str
    llm_answers_db: str
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_timeout_s: float
    llm_max_retries: int
    embed_model: str
    triage_db: str
    checkpoint_db: str
    llm_seed: int | None = None


def get_settings() -> Settings:
    # read env on every call so tests can monkeypatch without reload tricks
    backend = os.getenv("LLM_BACKEND", "local")
    if backend not in BACKENDS:
        raise ValueError(f"LLM_BACKEND={backend!r}; expected one of {BACKENDS}")
    return Settings(
        llm_backend=backend,
        llm_answers_db=os.getenv("LLM_ANSWERS_DB", "data/llm_answers.sqlite"),
        llm_base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        # ollama ignores the key, but the openai client refuses to start without one
        llm_api_key=os.getenv("LLM_API_KEY", "ollama"),
        llm_model=os.getenv("LLM_MODEL", "qwen3.5:9b"),
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "120")),
        llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
        embed_model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
        # issues, embeddings and the actions table the api writes approved actions to
        triage_db=os.getenv("TRIAGE_DB", "data/triage.sqlite"),
        # paused served runs; separate file so deleting it drops pending reviews, not data
        checkpoint_db=os.getenv("CHECKPOINT_DB", "data/checkpoints.sqlite"),
        # temp 0 alone isn't repeatable on ollama across sessions (#11346); a seed fixes the
        # sampler's draws, not gpu batching, so evals still run several passes (ADR 0013)
        llm_seed=int(seed) if (seed := os.getenv("LLM_SEED")) else None,
    )
