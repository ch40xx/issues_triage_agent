"""Single entry point for every model call: one place to log tokens, latency and cost."""

import json
import logging
import time
from typing import Any

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError

from triage_agent.config import PRICES_PER_1M, Settings, get_settings
from triage_agent.llm import answers

logger = logging.getLogger("triage_agent.llm")


class Usage(BaseModel):
    model: str
    prompt_tokens: int
    completion_tokens: int
    # ollama doesn't report reasoning tokens separately, so also keep the reasoning text length
    reasoning_tokens: int | None
    reasoning_chars: int
    # estimated from the text when the server sent reasoning but left it out of usage (ollama),
    # so the run budget still sees what thinking spent; 0 when the server counted it
    unreported_reasoning_tokens: int = 0
    # subagent backend: nobody has answered this request yet; it's queued in the answer store
    pending: bool = False
    latency_ms: float
    # None means "no price known", which is different from "free"
    est_cost_usd: float | None


class ChatResult(BaseModel):
    text: str
    finish_reason: str | None
    usage: Usage


class EmbedResult(BaseModel):
    vectors: list[list[float]]
    usage: Usage


# qwen's tokenizer runs ~4 chars per token on english; 3 overestimates, so a budget built on it
# errs toward stopping early rather than late
CHARS_PER_TOKEN_EST = 3


def _est_tokens(chars: int) -> int:
    return -(-chars // CHARS_PER_TOKEN_EST)


def _from_answer_store(
    messages: list[ChatCompletionMessageParam], response_format: dict[str, Any] | None
) -> ChatResult:
    """Subagent backend: the stored answer, or queue the request and come back pending."""
    conn = answers.connect(get_settings().llm_answers_db)
    try:
        key = answers.request_key(list(messages), response_format)
        hit = answers.lookup(conn, key)
        if hit is None:
            schema = response_format["json_schema"]["schema"] if response_format else None
            answers.enqueue(conn, key, list(messages), schema)
    finally:
        conn.close()
    if hit is None:
        usage = Usage(
            model="pending",
            prompt_tokens=0,
            completion_tokens=0,
            reasoning_tokens=None,
            reasoning_chars=0,
            latency_ms=0.0,
            est_cost_usd=None,
            pending=True,
        )
        return ChatResult(text="", finish_reason="pending", usage=usage)
    text, source = hit
    # a subagent reports no per-request usage; estimates keep the run budget working
    prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
    usage = Usage(
        model=source,
        prompt_tokens=_est_tokens(prompt_chars),
        completion_tokens=_est_tokens(len(text)),
        reasoning_tokens=None,
        reasoning_chars=0,
        latency_ms=0.0,  # not measured; run meta says so
        est_cost_usd=None,  # paid through the claude plan, not per token
    )
    logger.info(json.dumps({"event": "llm_answer_replayed", **usage.model_dump()}))
    return ChatResult(text=text, finish_reason="stop", usage=usage)


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    price = PRICES_PER_1M.get(model)
    if price is None:
        return None
    price_in, price_out = price
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000


def make_client(settings: Settings) -> OpenAI:
    # the sdk already retries connection errors / 429 / 5xx with backoff
    return OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )


def _log_failure(event: str, model: str, start: float, exc: Exception) -> None:
    latency_ms = (time.perf_counter() - start) * 1000
    logger.error(
        json.dumps(
            {
                "event": event,
                "model": model,
                "latency_ms": round(latency_ms, 1),
                "error": type(exc).__name__,
            }
        )
    )


def chat(
    messages: list[ChatCompletionMessageParam],
    *,
    model: str | None = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    thinking: bool = False,
    response_format: dict[str, Any] | None = None,
    client: OpenAI | None = None,
) -> ChatResult:
    settings = get_settings()
    if settings.llm_backend == "subagent" and client is None:
        return _from_answer_store(messages, response_format)
    model = model or settings.llm_model
    client = client or make_client(settings)

    kwargs = {}
    if not thinking:
        # qwen3.5 thinks by default and can burn the whole max_tokens on it, returning ""
        kwargs["reasoning_effort"] = "none"
    if response_format is not None:
        kwargs["response_format"] = response_format
    if settings.llm_seed is not None:
        kwargs["seed"] = settings.llm_seed

    start = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )
    except Exception as exc:
        _log_failure("llm_call_failed", model, start, exc)
        raise
    latency_ms = (time.perf_counter() - start) * 1000

    choice = resp.choices[0]
    text = choice.message.content or ""
    reasoning = getattr(choice.message, "reasoning", None) or ""
    details = resp.usage.completion_tokens_details if resp.usage else None
    prompt_tokens = resp.usage.prompt_tokens if resp.usage else 0
    completion_tokens = resp.usage.completion_tokens if resp.usage else 0
    reasoning_tokens = details.reasoning_tokens if details else None
    unreported = _est_tokens(len(reasoning)) if reasoning and reasoning_tokens is None else 0

    usage = Usage(
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        reasoning_chars=len(reasoning),
        unreported_reasoning_tokens=unreported,
        latency_ms=round(latency_ms, 1),
        est_cost_usd=estimate_cost(model, prompt_tokens, completion_tokens),
    )
    logger.info(
        json.dumps(
            {"event": "llm_call", "finish_reason": choice.finish_reason, **usage.model_dump()}
        )
    )
    if not text and choice.finish_reason == "length":
        logger.warning(
            json.dumps({"event": "llm_empty_truncated", "model": model, "max_tokens": max_tokens})
        )

    return ChatResult(text=text, finish_reason=choice.finish_reason, usage=usage)


def chat_structured[T: BaseModel](
    messages: list[ChatCompletionMessageParam],
    schema: type[T],
    **kwargs: Any,
) -> tuple[T | None, ChatResult]:
    """Constrain output to `schema`. None means the reply didn't validate; callers count that."""
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "schema": schema.model_json_schema(),
            "strict": True,
        },
    }
    result = chat(messages, response_format=response_format, **kwargs)
    if result.usage.pending:
        return None, result  # no answer yet, not a wrong one
    try:
        return schema.model_validate_json(result.text), result
    except ValidationError:
        logger.warning(
            json.dumps(
                {
                    "event": "llm_parse_failed",
                    "model": result.usage.model,
                    "text": result.text[:200],
                }
            )
        )
        return None, result


def embed(
    texts: list[str], *, model: str | None = None, client: OpenAI | None = None
) -> EmbedResult:
    """Embed a batch of texts. Logged like chat calls so index builds show up in token totals."""
    settings = get_settings()
    model = model or settings.embed_model
    client = client or make_client(settings)

    start = time.perf_counter()
    try:
        resp = client.embeddings.create(model=model, input=texts)
    except Exception as exc:
        _log_failure("embed_call_failed", model, start, exc)
        raise
    latency_ms = (time.perf_counter() - start) * 1000

    prompt_tokens = resp.usage.prompt_tokens if resp.usage else 0
    usage = Usage(
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        reasoning_tokens=None,
        reasoning_chars=0,
        latency_ms=round(latency_ms, 1),
        est_cost_usd=estimate_cost(model, prompt_tokens, 0),
    )
    logger.info(json.dumps({"event": "embed_call", "n_inputs": len(texts), **usage.model_dump()}))
    # the api returns an index per input; don't trust the list order
    vectors = [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
    return EmbedResult(vectors=vectors, usage=usage)
