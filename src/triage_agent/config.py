import os
from dataclasses import dataclass

# usd per 1M tokens (input, output). local models are free to run; hosted prices get added
# only when a hosted model is actually used, with the source noted next to the entry.
PRICES_PER_1M: dict[str, tuple[float, float]] = {
    "qwen3.5:9b": (0.0, 0.0),
    "gpt-oss:20b": (0.0, 0.0),
    "nomic-embed-text": (0.0, 0.0),
}


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_timeout_s: float
    llm_max_retries: int
    embed_model: str


def get_settings() -> Settings:
    # read env on every call so tests can monkeypatch without reload tricks
    return Settings(
        llm_base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        # ollama ignores the key, but the openai client refuses to start without one
        llm_api_key=os.getenv("LLM_API_KEY", "ollama"),
        llm_model=os.getenv("LLM_MODEL", "qwen3.5:9b"),
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "120")),
        llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
        embed_model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
    )
