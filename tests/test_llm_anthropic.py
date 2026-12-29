import types

import pytest

from moderation.llm_anthropic import AnthropicClient
from moderation.llm_reviewer import PermanentLLMError, TransientLLMError

anthropic = pytest.importorskip("anthropic")
httpx = pytest.importorskip("httpx")


class StubSDK:
    """Mimics client.messages.create(...)."""

    def __init__(self, result):
        self.result = result
        self.kwargs = None
        self.messages = types.SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def reply(text):
    return types.SimpleNamespace(
        content=[types.SimpleNamespace(type="text", text=text)],
        usage=types.SimpleNamespace(input_tokens=11, output_tokens=7),
    )


REQ = httpx.Request("POST", "https://api.example.test/v1/messages")


def status_error(code):
    return anthropic.APIStatusError("x", response=httpx.Response(code, request=REQ), body=None)


def test_success_returns_text_and_tokens():
    stub = StubSDK(reply("hello"))
    out = AnthropicClient("m", sdk_client=stub).complete("SYS", "USER", 5)
    assert (out.text, out.input_tokens, out.output_tokens) == ("hello", 11, 7)
    assert stub.kwargs["system"] == "SYS" and stub.kwargs["timeout"] == 5


@pytest.mark.parametrize(
    "error",
    [
        anthropic.APITimeoutError(request=REQ),
        anthropic.APIConnectionError(message="down", request=REQ),
        status_error(429),
        status_error(500),
        status_error(529),
    ],
)
def test_retryable_errors_are_transient(error):
    with pytest.raises(TransientLLMError):
        AnthropicClient("m", sdk_client=StubSDK(error)).complete("s", "u", 5)


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_other_errors_are_permanent(code):
    with pytest.raises(PermanentLLMError):
        AnthropicClient("m", sdk_client=StubSDK(status_error(code))).complete("s", "u", 5)


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(PermanentLLMError, match="LLM_API_KEY"):
        AnthropicClient("m")