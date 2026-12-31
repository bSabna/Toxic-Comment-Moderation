import json

import pytest

from moderation.eval_cache import CachingLLMClient
from moderation.fake_llm import FakeLLM, verdict_json
from moderation.llm_reviewer import LLMResponse, PermanentLLMError, TransientLLMError

GOOD = verdict_json("toxic", 0.9, "Insult")
SYS, USER = "system", "<comment>\nhello\n</comment>"


class Inner(FakeLLM):
    last_request_seconds = 0.25


def make(tmp_path, script=None, default=None, **kw):
    inner = Inner(script, default)
    return CachingLLMClient(inner, tmp_path, "test-model", **kw), inner


def test_second_identical_call_is_served_from_cache(tmp_path):
    client, inner = make(tmp_path, [GOOD])
    a = client.complete(SYS, USER, 5)
    b = client.complete(SYS, USER, 5)
    assert a.text == b.text == GOOD
    assert len(inner.calls) == 1 and client.new_calls == 1 and client.cache_hits == 1
    assert client.events[0]["cached"] is False and client.events[1]["cached"] is True
    assert client.events[1]["latency_s"] == 0.25  # the original API time, not the instant cache read


def test_cache_survives_a_restart(tmp_path):
    client, inner = make(tmp_path, [GOOD])
    client.complete(SYS, USER, 5)
    again, inner2 = make(tmp_path, default=GOOD)
    resp = again.complete(SYS, USER, 5)
    assert resp.text == GOOD and inner2.calls == [] and again.cache_hits == 1


def test_different_comment_model_or_salt_gives_a_different_key(tmp_path):
    client, inner = make(tmp_path, default=GOOD)
    client.complete(SYS, USER, 5)
    client.complete(SYS, USER.replace("hello", "bye"), 5)
    client.salt = 1
    client.complete(SYS, USER, 5)
    assert len(inner.calls) == 3
    other_model = CachingLLMClient(Inner(default=GOOD), tmp_path, "other-model")
    other_model.complete(SYS, USER, 5)
    assert len(other_model.inner.calls) == 1


def test_invalid_replies_are_not_cached_so_a_retry_asks_again(tmp_path):
    client, inner = make(tmp_path, ["garbage", GOOD])
    assert client.complete(SYS, USER, 5).text == "garbage"
    assert client.complete(SYS, USER, 5).text == GOOD
    assert len(inner.calls) == 2
    log = client.call_log_summary()
    assert log["invalid_output"] == 1 and log["ok"] == 1 and log["valid_output_rate"] == 0.5


def test_pauses_after_consecutive_failures(tmp_path):
    client, inner = make(tmp_path, default=TransientLLMError("429"), max_consecutive_failures=3)
    for _ in range(3):
        with pytest.raises(TransientLLMError):
            client.complete(SYS, USER, 5)
    assert client.exhausted and "3 API calls failed in a row" in client.exhausted_reason
    calls = len(inner.calls)
    with pytest.raises(PermanentLLMError, match="paused"):
        client.complete(SYS, USER + "x", 5)
    assert len(inner.calls) == calls  # no more hammering the API


def test_a_success_resets_the_failure_streak(tmp_path):
    client, _ = make(tmp_path, [TransientLLMError("x"), TransientLLMError("x"), GOOD, TransientLLMError("x"), TransientLLMError("x")], max_consecutive_failures=3)
    for user in ("a", "b"):
        with pytest.raises(TransientLLMError):
            client.complete(SYS, user, 5)
    client.complete(SYS, "c", 5)
    for user in ("d", "e"):
        with pytest.raises(TransientLLMError):
            client.complete(SYS, user, 5)
    assert not client.exhausted


def test_permanent_error_pauses_immediately(tmp_path):
    client, _ = make(tmp_path, [PermanentLLMError("HTTP 401")])
    with pytest.raises(PermanentLLMError):
        client.complete(SYS, USER, 5)
    assert client.exhausted and "HTTP 401" in client.exhausted_reason


def test_max_new_calls_stops_cleanly_but_cached_answers_still_flow(tmp_path):
    client, inner = make(tmp_path, default=GOOD, max_new_calls=2)
    client.complete(SYS, "u1", 5)
    client.complete(SYS, "u2", 5)
    with pytest.raises(PermanentLLMError):
        client.complete(SYS, "u3", 5)
    assert client.exhausted and "limit of 2 new API calls" in client.exhausted_reason
    assert client.complete(SYS, "u1", 5).text == GOOD  # cache hits never count


def test_cache_only_mode_reports_a_miss(tmp_path):
    client = CachingLLMClient(None, tmp_path, "test-model")
    with pytest.raises(PermanentLLMError):
        client.complete(SYS, USER, 5)
    assert client.exhausted and "cache-only" in client.exhausted_reason


def test_requests_containing_personal_data_are_counted(tmp_path):
    client, _ = make(tmp_path, default=GOOD)
    client.complete(SYS, "<comment>\nmail jo@mail.com\n</comment>", 5)
    client.complete(SYS, USER, 5)
    assert client.requests_with_pii == 1


def test_call_log_keeps_tokens_and_never_stores_comment_text(tmp_path):
    client, _ = make(tmp_path, [LLMResponse(GOOD, 120, 30)])
    client.complete(SYS, "<comment>\nsecret words here\n</comment>", 5)
    raw_log = (tmp_path / "llm_calls.jsonl").read_text()
    assert "secret" not in raw_log
    row = json.loads(raw_log.splitlines()[0])
    assert (row["outcome"], row["input_tokens"], row["output_tokens"]) == ("ok", 120, 30)
    summary = client.call_log_summary()
    assert summary["total_api_calls"] == 1 and summary["api_error_rate"] == 0.0 and summary["api_latencies_s"] == [0.25]