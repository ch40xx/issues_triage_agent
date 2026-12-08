import json
import logging
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from triage_agent import config
from triage_agent.llm.client import chat, embed, estimate_cost


def make_response(
    content: str | None = "bug",
    reasoning: str | None = None,
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 2,
    reasoning_tokens: int | None = None,
) -> ChatCompletion:
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning"] = reasoning
    # validate a real sdk object so tests break if the response shape we rely on changes
    return ChatCompletion.model_validate(
        {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "qwen3.5:9b",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                # openai reports reasoning inside completion_tokens and breaks it out here;
                # ollama sends neither
                **(
                    {"completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}
                    if reasoning_tokens is not None
                    else {}
                ),
            },
        }
    )


class FakeCompletions:
    def __init__(self, response=None, exc: Exception | None = None):
        self.response = response
        self.exc = exc
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        return self.response


def fake_client(completions: FakeCompletions):
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


MSGS = [{"role": "user", "content": "label this"}]


def json_lines(caplog) -> list[dict]:
    return [json.loads(r.getMessage()) for r in caplog.records if r.name == "triage_agent.llm"]


def test_returns_text_and_usage():
    result = chat(MSGS, model="qwen3.5:9b", client=fake_client(FakeCompletions(make_response())))
    assert result.text == "bug"
    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 2
    assert result.usage.est_cost_usd == 0.0
    assert result.usage.latency_ms >= 0


def test_thinking_off_sends_reasoning_effort_none():
    completions = FakeCompletions(make_response())
    chat(MSGS, client=fake_client(completions))
    assert completions.calls[0]["reasoning_effort"] == "none"


def test_thinking_on_omits_reasoning_effort():
    completions = FakeCompletions(make_response(reasoning="hmm"))
    result = chat(MSGS, thinking=True, client=fake_client(completions))
    assert "reasoning_effort" not in completions.calls[0]
    assert result.usage.reasoning_chars == 3


def test_seed_sent_only_when_set(monkeypatch):
    monkeypatch.delenv("LLM_SEED", raising=False)
    completions = FakeCompletions(make_response())
    chat(MSGS, client=fake_client(completions))
    assert "seed" not in completions.calls[0]
    monkeypatch.setenv("LLM_SEED", "2")
    chat(MSGS, client=fake_client(completions))
    assert completions.calls[1]["seed"] == 2


def test_model_defaults_to_env(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "some-hosted-model")
    completions = FakeCompletions(make_response())
    result = chat(MSGS, client=fake_client(completions))
    assert completions.calls[0]["model"] == "some-hosted-model"
    assert result.usage.est_cost_usd is None


def test_estimate_cost(monkeypatch):
    monkeypatch.setitem(config.PRICES_PER_1M, "paid", (1.0, 4.0))
    assert estimate_cost("paid", 1_000_000, 500_000) == pytest.approx(3.0)
    assert estimate_cost("unknown", 10, 10) is None


def test_logs_one_json_line_per_call(caplog):
    caplog.set_level(logging.INFO, logger="triage_agent.llm")
    chat(MSGS, model="qwen3.5:9b", client=fake_client(FakeCompletions(make_response())))
    lines = json_lines(caplog)
    assert len(lines) == 1
    assert lines[0]["event"] == "llm_call"
    assert {"model", "prompt_tokens", "completion_tokens", "latency_ms", "est_cost_usd"} <= set(
        lines[0]
    )


def test_warns_when_truncated_to_empty(caplog):
    caplog.set_level(logging.INFO, logger="triage_agent.llm")
    resp = make_response(content="", reasoning="x" * 50, finish_reason="length")
    chat(MSGS, thinking=True, client=fake_client(FakeCompletions(resp)))
    assert any(line["event"] == "llm_empty_truncated" for line in json_lines(caplog))


def test_failure_is_logged_and_reraised(caplog):
    caplog.set_level(logging.INFO, logger="triage_agent.llm")
    with pytest.raises(TimeoutError):
        chat(MSGS, client=fake_client(FakeCompletions(exc=TimeoutError())))
    assert json_lines(caplog)[-1]["event"] == "llm_call_failed"


class FakeEmbeddings:
    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def test_embed_orders_by_index_and_logs_usage(caplog):
    from openai.types import CreateEmbeddingResponse

    response = CreateEmbeddingResponse.model_validate(
        {
            "object": "list",
            "model": "nomic-embed-text",
            "data": [
                {"object": "embedding", "index": 1, "embedding": [0.0, 1.0]},
                {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
            ],
            "usage": {"prompt_tokens": 7, "total_tokens": 7},
        }
    )
    fake = FakeEmbeddings(response)
    client = SimpleNamespace(embeddings=fake)
    with caplog.at_level(logging.INFO, logger="triage_agent.llm"):
        result = embed(["a", "b"], model="nomic-embed-text", client=client)
    assert result.vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert result.usage.prompt_tokens == 7 and result.usage.est_cost_usd == 0.0
    assert fake.calls[0]["input"] == ["a", "b"]
    logged = json.loads(caplog.records[-1].message)
    assert logged["event"] == "embed_call" and logged["n_inputs"] == 2


def test_reasoning_the_server_left_out_of_usage_is_estimated():
    # ollama: 2 completion tokens for the answer, the reasoning text uncounted
    completions = FakeCompletions(make_response(reasoning="x" * 300))
    result = chat(MSGS, thinking=True, client=fake_client(completions))
    assert result.usage.completion_tokens == 2
    assert result.usage.unreported_reasoning_tokens == 100


def test_reasoning_the_server_counted_is_not_added_twice():
    resp = make_response(reasoning="x" * 300, completion_tokens=80, reasoning_tokens=78)
    result = chat(MSGS, thinking=True, client=fake_client(FakeCompletions(resp)))
    assert result.usage.reasoning_tokens == 78
    assert result.usage.unreported_reasoning_tokens == 0
