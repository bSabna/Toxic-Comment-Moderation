import copy
import json

import httpx
import pytest

from moderation.config import load_config
from moderation.fake_llm import verdict_json
from moderation.llm_factory import build_client
from moderation.llm_openai_compat import OpenAICompatClient
from moderation.llm_reviewer import LLMReviewer, PermanentLLMError, TransientLLMError

URL = "https://api.example.test/v1"


def make_client(handler, **kwargs):
    http = httpx.Client(transport=httpx.MockTransport(handler))
    kwargs.setdefault("api_key", "secret-key-123")
    return OpenAICompatClient(URL, "test-model", http_client=http, **kwargs)


def ok_body(text, prompt_tokens=50, completion_tokens=10):
    return {
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def test_success_parses_text_and_tokens_and_sends_expected_request():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["Authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=ok_body("hello"))

    client = make_client(handler, reasoning_effort="low", max_output_tokens=777)
    resp = client.complete("SYS", "USER", timeout=5)

    assert (resp.text, resp.input_tokens, resp.output_tokens) == ("hello", 50, 10)
    assert seen["url"] == URL + "/chat/completions"
    assert seen["auth"] == "Bearer secret-key-123"
    body = seen["body"]
    assert body["model"] == "test-model"
    assert body["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
    assert body["max_completion_tokens"] == 777
    assert body["reasoning_effort"] == "low"


def test_reasoning_effort_omitted_when_not_set():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=ok_body("x"))

    make_client(handler).complete("s", "u", 5)
    assert "reasoning_effort" not in seen["body"]


@pytest.mark.parametrize("code", [408, 409, 429, 500, 502, 503, 529])
def test_retryable_statuses_are_transient(code):
    client = make_client(lambda r: httpx.Response(code, text="busy"))
    with pytest.raises(TransientLLMError):
        client.complete("s", "u", 5)


@pytest.mark.parametrize("code", [400, 401, 403, 404, 413])
def test_other_client_errors_are_permanent(code):
    client = make_client(lambda r: httpx.Response(code, text="nope"))
    with pytest.raises(PermanentLLMError):
        client.complete("s", "u", 5)


def test_timeout_and_connection_errors_are_transient():
    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request):
        raise httpx.ConnectError("down", request=request)

    for handler in (timeout, refused):
        with pytest.raises(TransientLLMError):
            make_client(handler).complete("s", "u", 5)


@pytest.mark.parametrize("body", [{"nope": 1}, {"choices": []}, {"choices": [{"message": None}]}])
def test_malformed_success_body_is_transient(body):
    client = make_client(lambda r: httpx.Response(200, json=body))
    with pytest.raises(TransientLLMError):
        client.complete("s", "u", 5)


def test_not_json_body_is_transient():
    client = make_client(lambda r: httpx.Response(200, text="<html>oops</html>"))
    with pytest.raises(TransientLLMError):
        client.complete("s", "u", 5)


def test_empty_content_returns_empty_text_for_the_reviewer_to_reject():
    client = make_client(lambda r: httpx.Response(200, json=ok_body(None)))
    assert client.complete("s", "u", 5).text == ""


def test_error_messages_never_contain_the_api_key_or_response_body():
    client = make_client(lambda r: httpx.Response(401, text="bad key secret-key-123 echoed"))
    with pytest.raises(PermanentLLMError) as exc:
        client.complete("s", "u", 5)
    assert "secret-key-123" not in str(exc.value) and "echoed" not in str(exc.value)


def test_missing_api_key_is_a_clear_permanent_error(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(PermanentLLMError, match="LLM_API_KEY"):
        OpenAICompatClient(URL, "m")


def test_key_can_come_from_environment(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "from-env")
    seen = {}

    def handler(request):
        seen["auth"] = request.headers["Authorization"]
        return httpx.Response(200, json=ok_body("x"))

    http = httpx.Client(transport=httpx.MockTransport(handler))
    OpenAICompatClient(URL, "m", http_client=http).complete("s", "u", 5)
    assert seen["auth"] == "Bearer from-env"


def test_calls_are_spaced_out_by_the_minimum_interval():
    sleeps, now = [], [100.0]
    client = make_client(
        lambda r: httpx.Response(200, json=ok_body("x")),
        min_interval_seconds=6.0,
        sleep=sleeps.append,
        clock=lambda: now[0],
    )
    client.complete("s", "u", 5)
    assert sleeps == []  # first call goes straight through
    now[0] += 2.0
    client.complete("s", "u", 5)
    assert sleeps == [pytest.approx(4.0)]  # waits the remaining 4 seconds
    now[0] += 10.0
    client.complete("s", "u", 5)
    assert len(sleeps) == 1  # already past the interval, no extra wait


def test_end_to_end_with_the_reviewer():
    cfg = copy.deepcopy(load_config())
    client = make_client(lambda r: httpx.Response(200, json=ok_body(verdict_json("toxic", 0.9, "Insult."))))
    out = LLMReviewer(client, cfg, sleep=lambda s: None).review("You are a total idiot")
    assert out.ok and out.verdict.label == "toxic"
    assert (out.input_tokens, out.output_tokens) == (50, 10)


def test_reviewer_retries_through_a_429_then_succeeds():
    cfg = copy.deepcopy(load_config())
    responses = [httpx.Response(429, text="slow down"), httpx.Response(200, json=ok_body(verdict_json()))]
    client = make_client(lambda r: responses.pop(0))
    sleeps = []
    out = LLMReviewer(client, cfg, sleep=sleeps.append).review("an ordinary comment")
    assert out.ok and len(out.attempts) == 2 and sleeps == [1]


# ---------------------------------------------------------------- factory


def test_factory_builds_groq_client_from_default_config(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "k")
    client = build_client(load_config())
    assert isinstance(client, OpenAICompatClient)
    assert client.url == "https://api.groq.com/openai/v1/chat/completions"
    assert client.model == "openai/gpt-oss-120b"
    assert client.reasoning_effort == "low"


def test_factory_rejects_unknown_provider():
    cfg = copy.deepcopy(load_config())
    cfg["llm"]["provider"] = "mystery"
    with pytest.raises(ValueError):
        build_client(cfg)


def test_factory_fails_clearly_without_a_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(PermanentLLMError):
        build_client(load_config())


def test_last_request_seconds_is_recorded_for_success_and_failure():
    client = make_client(lambda request: httpx.Response(200, json=ok_body("hi")))
    client.complete("S", "U", timeout=5)
    assert client.last_request_seconds is not None and client.last_request_seconds >= 0

    def boom(request):
        raise httpx.ConnectError("down")

    failing = make_client(boom)
    with pytest.raises(TransientLLMError):
        failing.complete("S", "U", timeout=5)
    assert failing.last_request_seconds is not None