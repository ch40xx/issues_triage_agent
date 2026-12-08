import openai
import pytest

from triage_agent.llm.client import chat


@pytest.mark.ollama
def test_live_call_returns_text_with_thinking_off():
    try:
        result = chat(
            [{"role": "user", "content": "Reply with the single word: ok"}], max_tokens=20
        )
    except openai.APIConnectionError:
        pytest.skip("ollama not reachable")
    # the regression this guards: thinking eating the whole budget and leaving no answer
    assert result.text.strip()
    assert result.usage.completion_tokens > 0
    assert result.usage.reasoning_chars == 0
