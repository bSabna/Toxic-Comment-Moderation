import threading
import time

import pytest
from fastapi.testclient import TestClient

from moderation.api import RateLimiter, create_app
from moderation.fake_llm import verdict_json

from test_pipeline import build  # noqa: F401  (shared test helper)


def make_client(tmp_path, score=0.02, api_key=None, with_llm=False, script=None, cfg_changes=None, clock=None, **kw):
    pipeline, fake = build(tmp_path, score, script=script, with_llm=with_llm, cfg_changes=cfg_changes)
    extra = {"clock": clock} if clock else {}
    app = create_app(pipeline, api_key=api_key, **extra)
    return TestClient(app, **kw), pipeline, fake


# ------------------------------------------------------------------ basics


def test_health_reports_model_and_llm_state(tmp_path):
    client, _, _ = make_client(tmp_path)
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_version"] == "test-model-1"
    assert body["llm_enabled"] is False and body["llm_breaker"] is None


def test_health_with_llm_shows_breaker_and_usage(tmp_path):
    client, _, _ = make_client(tmp_path, with_llm=True)
    body = client.get("/health").json()
    assert body["llm_enabled"] is True and body["llm_breaker"] == "closed" and body["llm_calls_used"] == 0


def test_moderate_confident_clean_comment(tmp_path):
    client, _, _ = make_client(tmp_path, score=0.02)
    r = client.post("/moderate", json={"text": "Lovely video", "comment_id": "abc-1"})
    assert r.status_code == 200
    body = r.json()
    assert body["comment_id"] == "abc-1"
    assert (body["decision"], body["label"], body["source"]) == ("allow", "not_toxic", "classifier")
    assert body["path"] == ["validate", "mask", "classify", "decide"]
    assert body["masked_text"] == "Lovely video" and body["pii_masked"] == {}


def test_comment_id_is_generated_when_missing(tmp_path):
    client, _, _ = make_client(tmp_path)
    a = client.post("/moderate", json={"text": "hi there"}).json()["comment_id"]
    b = client.post("/moderate", json={"text": "hi there"}).json()["comment_id"]
    assert a != b and len(a) == 32


def test_moderate_returns_masked_text_and_logs_stay_clean(tmp_path):
    client, p, _ = make_client(tmp_path)
    body = client.post("/moderate", json={"text": "mail jo@mail.com you fool"}).json()
    assert body["masked_text"] == "mail [EMAIL] you fool" and body["pii_masked"] == {"EMAIL": 1}
    assert "jo@mail.com" not in (tmp_path / "audit.jsonl").read_text()


def test_unsure_comment_uses_the_llm(tmp_path):
    client, _, fake = make_client(tmp_path, score=0.5, with_llm=True, script=[verdict_json("toxic", 0.95, "Insult")])
    body = client.post("/moderate", json={"text": "borderline comment"}).json()
    assert (body["decision"], body["source"], body["llm_confidence"]) == ("block", "llm", 0.95)
    assert len(fake.calls) == 1


# ------------------------------------------------------------------ input validation


@pytest.mark.parametrize(
    "payload",
    [{}, {"text": None}, {"text": 123}, {"text": "ok", "comment_id": "bad id with spaces"}, {"text": "ok", "comment_id": "x" * 65}],
)
def test_bad_requests_are_rejected_with_422(tmp_path, payload):
    client, _, _ = make_client(tmp_path)
    assert client.post("/moderate", json=payload).status_code == 422


def test_oversized_text_is_rejected_with_413(tmp_path):
    client, p, _ = make_client(tmp_path)
    r = client.post("/moderate", json={"text": "x" * 10_001})
    assert r.status_code == 413
    assert not (tmp_path / "audit.jsonl").exists()  # nothing was processed


def test_huge_body_is_rejected_before_parsing(tmp_path):
    client, _, _ = make_client(tmp_path)
    r = client.post("/moderate", content=b"x" * 100_000, headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_text_over_pipeline_limit_goes_to_a_human(tmp_path):
    client, _, _ = make_client(tmp_path)
    body = client.post("/moderate", json={"text": "x" * 3000}).json()
    assert (body["decision"], body["reason"]) == ("human_review", "invalid_input:too_long")


# ------------------------------------------------------------------ api key


def test_api_key_is_required_when_configured(tmp_path):
    client, _, _ = make_client(tmp_path, api_key="s3cret-key")
    body = {"text": "hello"}
    assert client.post("/moderate", json=body).status_code == 401
    assert client.post("/moderate", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/moderate", json=body, headers={"X-API-Key": "s3cret-key"}).status_code == 200
    for path in ("/stats", "/review-queue"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"X-API-Key": "s3cret-key"}).status_code == 200
    assert client.post("/review-queue/x/resolve", json={"decision": "allow", "reviewer": "d"}).status_code == 401


def test_health_stays_open_when_a_key_is_configured(tmp_path):
    client, _, _ = make_client(tmp_path, api_key="s3cret-key")
    assert client.get("/health").status_code == 200


def test_no_key_configured_means_open_access(tmp_path):
    client, _, _ = make_client(tmp_path)
    assert client.post("/moderate", json={"text": "hello"}).status_code == 200


# ------------------------------------------------------------------ rate limit


def test_rate_limiter_unit():
    now = [0.0]
    limiter = RateLimiter(2, window=60, clock=lambda: now[0])
    assert limiter.check("a") is None and limiter.check("a") is None
    assert limiter.check("a") == pytest.approx(60)
    assert limiter.check("b") is None  # other clients are unaffected
    now[0] = 61
    assert limiter.check("a") is None


def test_api_returns_429_with_retry_after(tmp_path):
    now = [0.0]
    client, _, _ = make_client(
        tmp_path, cfg_changes={"api": {"max_requests_per_minute": 3}}, clock=lambda: now[0]
    )
    for _ in range(3):
        assert client.post("/moderate", json={"text": "hello"}).status_code == 200
    r = client.post("/moderate", json={"text": "hello"})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    now[0] = 61
    assert client.post("/moderate", json={"text": "hello"}).status_code == 200


# ------------------------------------------------------------------ stats


def test_stats_count_decisions_and_reasons(tmp_path):
    client, _, _ = make_client(tmp_path, score=0.5)  # no LLM: everything unsure goes to a human
    client.post("/moderate", json={"text": "first"})
    client.post("/moderate", json={"text": "second"})
    client.post("/moderate", json={"text": "   "})  # empty -> allow
    stats = client.get("/stats").json()
    assert stats["total"] == 3
    assert stats["decisions"] == {"human_review": 2, "allow": 1}
    assert stats["reasons"] == {"llm_unavailable": 2, "empty_input": 1}
    assert stats["llm"] is None


# ------------------------------------------------------------------ human review flow


def test_review_queue_flow_end_to_end(tmp_path):
    client, _, _ = make_client(tmp_path, score=0.5)
    client.post("/moderate", json={"text": "mail jo@mail.com maybe", "comment_id": "q1"})
    queue = client.get("/review-queue").json()
    assert queue["count"] == 1
    assert queue["items"][0]["masked_text"] == "mail [EMAIL] maybe"

    resolved = client.post("/review-queue/q1/resolve", json={"decision": "block", "reviewer": "Dana", "note": "abusive"})
    assert resolved.status_code == 200 and resolved.json()["human_decision"] == "block"
    assert client.get("/review-queue").json()["count"] == 0
    assert client.post("/review-queue/q1/resolve", json={"decision": "allow", "reviewer": "Sam"}).status_code == 409
    assert client.post("/review-queue/missing/resolve", json={"decision": "allow", "reviewer": "Sam"}).status_code == 404


def test_resolve_validates_the_body(tmp_path):
    client, _, _ = make_client(tmp_path, score=0.5)
    client.post("/moderate", json={"text": "borderline", "comment_id": "q1"})
    for bad in ({"decision": "maybe", "reviewer": "d"}, {"decision": "allow"}, {"decision": "allow", "reviewer": ""}):
        assert client.post("/review-queue/q1/resolve", json=bad).status_code == 422


def test_review_queue_limit_is_validated(tmp_path):
    client, _, _ = make_client(tmp_path)
    assert client.get("/review-queue?limit=0").status_code == 422
    assert client.get("/review-queue?limit=501").status_code == 422


# ------------------------------------------------------------------ robustness


def test_unexpected_error_gives_generic_500_without_leaking_the_comment(tmp_path):
    client, p, _ = make_client(tmp_path, raise_server_exceptions=False)

    def explode(comment_id, text):
        raise OSError(f"disk full while writing: {text}")

    p.moderate = explode
    r = client.post("/moderate", json={"text": "super secret comment text"})
    assert r.status_code == 500
    assert r.json() == {"detail": "Internal error"}
    assert "secret" not in r.text


def test_requests_are_processed_one_at_a_time(tmp_path):
    client, p, _ = make_client(tmp_path)
    inside, overlaps = [0], []
    real = p.moderate

    def watched(comment_id, text):
        inside[0] += 1
        overlaps.append(inside[0])
        time.sleep(0.02)
        try:
            return real(comment_id, text)
        finally:
            inside[0] -= 1

    p.moderate = watched
    results = []

    def call(i):
        results.append(client.post("/moderate", json={"text": f"comment {i}"}).status_code)

    threads = [threading.Thread(target=call, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results == [200] * 8
    assert max(overlaps) == 1  # never two at once
    assert len((tmp_path / "audit.jsonl").read_text().splitlines()) == 8