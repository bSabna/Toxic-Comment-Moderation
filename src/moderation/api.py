"""Phase 7: the web service (FastAPI).

    POST /moderate                          moderate one comment
    GET  /health                            is it running, which model, is the LLM breaker closed
    GET  /stats                             counts of decisions and LLM statistics
    GET  /review-queue                      comments waiting for a human
    POST /review-queue/{comment_id}/resolve a human records their decision
    GET  /docs                              interactive page to try everything in a browser

Protection built in:
  * Optional API key (X-API-Key header) on everything except /health.
  * Request size limit, checked before any processing (413).
  * Per-client rate limit (429 with Retry-After).
  * The pipeline runs one comment at a time (a lock), so the shared circuit breaker,
    call counter and log files are never updated by two requests at once.
  * Unexpected errors return a generic 500. Comment text is never put in an error.
"""

from __future__ import annotations

import hmac
import logging
import math
import os
import threading
import time
import uuid
from collections import Counter, defaultdict, deque
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from moderation.config import ROOT, load_config
from moderation.pipeline import ModerationPipeline, ResolutionError

log = logging.getLogger("moderation.api")

# ---------------------------------------------------------------- request / response models


class ModerateRequest(BaseModel):
    text: str
    comment_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.:-]{1,64}$")


class ModerateResponse(BaseModel):
    comment_id: str
    decision: Literal["allow", "block", "human_review"]
    label: str | None
    source: str
    path: list[str]
    classifier_prob: float | None
    llm_confidence: float | None
    reason: str | None
    masked_text: str | None
    pii_masked: dict[str, int]


class ResolveRequest(BaseModel):
    decision: Literal["allow", "block"]
    reviewer: str = Field(min_length=1, max_length=64)
    note: str | None = Field(default=None, max_length=200)


# ---------------------------------------------------------------- rate limiter


class RateLimiter:
    """Sliding-window limiter: at most `limit` requests per `window` seconds per client."""

    def __init__(self, limit: int, window: float = 60.0, clock=time.monotonic):
        self.limit, self.window, self._clock = limit, window, clock
        self._hits: dict[str, deque] = defaultdict(deque)

    def check(self, who: str) -> float | None:
        """None if allowed, otherwise the number of seconds to wait."""
        now = self._clock()
        hits = self._hits[who]
        while hits and now - hits[0] >= self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return self.window - (now - hits[0])
        hits.append(now)
        return None


# ---------------------------------------------------------------- app factory


def create_app(pipeline: ModerationPipeline, cfg: dict | None = None, api_key: str | None = None, clock=time.monotonic) -> FastAPI:
    cfg = cfg or pipeline.cfg
    api_cfg = cfg.get("api", {})
    max_chars = api_cfg.get("max_request_chars", 10_000)
    page_size = api_cfg.get("review_queue_page_size", 50)
    limiter = RateLimiter(api_cfg.get("max_requests_per_minute", 120), clock=clock)

    lock = threading.Lock()
    decisions: Counter = Counter()
    reasons: Counter = Counter()

    app = FastAPI(
        title="Hybrid Comment Moderation",
        description="Mask personal data, score with a fast classifier, ask an LLM only when unsure, "
        "and send anything risky to a human.",
        version="0.7.0",
    )

    # -- protection -------------------------------------------------------

    key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_key(provided: str | None = Depends(key_header)):
        if api_key and not (provided and hmac.compare_digest(provided.encode(), api_key.encode())):
            raise HTTPException(401, "Invalid or missing API key", headers={"WWW-Authenticate": "ApiKey"})

    def rate_limit(request: Request):
        who = request.client.host if request.client else "unknown"
        wait = limiter.check(who)
        if wait is not None:
            raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": str(max(1, math.ceil(wait)))})

    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > max_chars * 4 + 1024:
            return JSONResponse({"detail": f"Request too large (max {max_chars} characters of text)"}, status_code=413)
        return await call_next(request)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        log.error("Unhandled %s on %s", type(exc).__name__, request.url.path)  # never log the body
        return JSONResponse({"detail": "Internal error"}, status_code=500)

    # -- endpoints --------------------------------------------------------

    @app.post("/moderate", response_model=ModerateResponse, dependencies=[Depends(require_key), Depends(rate_limit)])
    def moderate(req: ModerateRequest):
        if len(req.text) > max_chars:
            raise HTTPException(413, f"Text too long (max {max_chars} characters)")
        comment_id = req.comment_id or uuid.uuid4().hex
        with lock:
            d = pipeline.moderate(comment_id, req.text)
            decisions[d.decision] += 1
            if d.reason:
                reasons[d.reason] += 1
        return ModerateResponse(
            comment_id=d.comment_id,
            decision=d.decision,
            label=d.label,
            source=d.source,
            path=d.path,
            classifier_prob=d.classifier_prob,
            llm_confidence=d.llm_confidence,
            reason=d.reason,
            masked_text=d.masked_text,
            pii_masked=d.pii_masked,
        )

    @app.get("/health")
    def health():
        reviewer = pipeline.reviewer
        return {
            "status": "ok",
            "model_version": pipeline.model_version,
            "llm_enabled": reviewer is not None,
            "llm_breaker": reviewer.breaker.state if reviewer else None,
            "llm_calls_used": reviewer.stats.calls if reviewer else 0,
            "llm_call_cap": cfg["llm"]["max_calls_per_run"],
        }

    @app.get("/stats", dependencies=[Depends(require_key)])
    def stats():
        with lock:
            return {
                "total": sum(decisions.values()),
                "decisions": dict(decisions),
                "reasons": dict(reasons),
                "llm": pipeline.reviewer.stats_dict() if pipeline.reviewer else None,
            }

    @app.get("/review-queue", dependencies=[Depends(require_key)])
    def review_queue(limit: int = Query(default=page_size, ge=1, le=500)):
        with lock:
            items = pipeline.pending_review(limit)
        return {"count": len(items), "items": items}

    @app.post("/review-queue/{comment_id}/resolve", dependencies=[Depends(require_key), Depends(rate_limit)])
    def resolve(comment_id: str, req: ResolveRequest):
        try:
            with lock:
                return pipeline.resolve(comment_id, req.decision, req.reviewer, req.note)
        except ResolutionError as exc:
            if exc.code == "not_found":
                raise HTTPException(404, "No such comment in the review queue")
            raise HTTPException(409, "This comment was already resolved")

    return app


def create_app_from_env() -> FastAPI:
    """Entry point for uvicorn (`--factory`): builds everything from settings.yaml and .env."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    cfg = load_config()
    pipeline = ModerationPipeline.from_config(cfg, use_llm=os.environ.get("MODERATION_NO_LLM") != "1")
    return create_app(pipeline, cfg, api_key=os.environ.get("MODERATION_API_KEY") or None)