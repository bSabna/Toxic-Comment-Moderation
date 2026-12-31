"""A caching, quota-aware wrapper around the LLM client, for the evaluation harness.

Why it exists:
  * Free LLM plans allow only a few hundred requests a day. Every answer is saved to disk the
    moment it arrives, so an evaluation can stop when the quota runs out and RESUME the next
    day without paying (or waiting) for the same comment twice.
  * The LLM-only and hybrid setups ask the LLM the same question for the same comment, so the
    answer is fetched once and reused. Raising the sample size later reuses everything cached.
  * Every real call is logged (outcome, latency, tokens), which gives honest operational
    statistics: valid-output rate, error rate and API latency.

Only VALID verdicts are cached; a malformed reply is not, so a retry asks again.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from moderation.llm_reviewer import (
    InvalidOutputError,
    LLMResponse,
    PermanentLLMError,
    TransientLLMError,
    parse_verdict,
)
from moderation.masking import contains_pii


class CachingLLMClient:
    def __init__(
        self,
        inner,
        cache_dir,
        model_name: str,
        max_new_calls: int | None = None,
        max_consecutive_failures: int = 3,
        clock=time.perf_counter,
    ):
        self.inner = inner  # None = cache-only mode
        self.model_name = model_name
        self.max_new_calls = max_new_calls
        self.max_consecutive_failures = max_consecutive_failures
        self._clock = clock
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.cache_dir / "llm_cache.jsonl"
        self.call_log_path = self.cache_dir / "llm_calls.jsonl"

        self.salt = 0  # changed by the consistency check to force fresh answers
        self.exhausted = False
        self.exhausted_reason: str | None = None
        self.new_calls = 0
        self.cache_hits = 0
        self.requests_with_pii = 0
        self.events: list[dict] = []
        self._consecutive_failures = 0
        self._cache: dict[str, dict] = {}
        if self.cache_path.exists():
            with open(self.cache_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        self._cache[rec["key"]] = rec

    # ------------------------------------------------------------------ helpers

    def key_for(self, system: str, user: str, salt: int | None = None) -> str:
        raw = f"{self.model_name}|{self.salt if salt is None else salt}|{system}|{user}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def is_cached(self, system: str, user: str) -> bool:
        return self.key_for(system, user) in self._cache

    def _append(self, path: Path, record: dict) -> None:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def _stop(self, reason: str) -> None:
        self.exhausted = True
        self.exhausted_reason = reason

    def _log_call(self, key: str, outcome: str, latency: float, resp: LLMResponse | None) -> None:
        self._append(
            self.call_log_path,
            {
                "key": key[:12],
                "salt": self.salt,
                "outcome": outcome,
                "latency_s": round(latency, 4),
                "input_tokens": resp.input_tokens if resp else 0,
                "output_tokens": resp.output_tokens if resp else 0,
            },
        )

    # ------------------------------------------------------------------ the LLMClient interface

    def complete(self, system: str, user: str, timeout: float) -> LLMResponse:
        if contains_pii(user):
            self.requests_with_pii += 1  # should stay 0: the pipeline masks first
        key = self.key_for(system, user)

        if key in self._cache:
            rec = self._cache[key]
            self.cache_hits += 1
            self.events.append(
                {"cached": True, "measured_s": 0.0, "latency_s": rec["latency_s"], "input_tokens": rec["input_tokens"], "output_tokens": rec["output_tokens"]}
            )
            return LLMResponse(rec["text"], rec["input_tokens"], rec["output_tokens"])

        if self.exhausted:
            raise PermanentLLMError(f"evaluation paused: {self.exhausted_reason}")
        if self.inner is None:
            self._stop("answer not in cache and running in cache-only mode")
            raise PermanentLLMError("not in cache")
        if self.max_new_calls is not None and self.new_calls >= self.max_new_calls:
            self._stop(f"reached the limit of {self.max_new_calls} new API calls for this run")
            raise PermanentLLMError("max new calls reached")

        started = self._clock()
        try:
            resp = self.inner.complete(system, user, timeout)
        except (TransientLLMError, PermanentLLMError) as exc:
            measured = self._clock() - started
            api_time = getattr(self.inner, "last_request_seconds", measured)
            kind = "transient_error" if isinstance(exc, TransientLLMError) else "permanent_error"
            self._log_call(key, kind, api_time, None)
            self.events.append({"cached": False, "measured_s": measured, "latency_s": api_time, "input_tokens": 0, "output_tokens": 0})
            self._consecutive_failures += 1
            if isinstance(exc, PermanentLLMError):
                self._stop(f"the API refused the request ({exc})")
            elif self._consecutive_failures >= self.max_consecutive_failures:
                self._stop(f"{self._consecutive_failures} API calls failed in a row ({exc}); the daily limit may be used up")
            raise

        measured = self._clock() - started
        api_time = getattr(self.inner, "last_request_seconds", measured)
        self.new_calls += 1
        self._consecutive_failures = 0
        self.events.append(
            {"cached": False, "measured_s": measured, "latency_s": api_time, "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens}
        )
        try:
            parse_verdict(resp.text)
        except InvalidOutputError:
            self._log_call(key, "invalid_output", api_time, resp)
            return resp  # not cached: a retry should ask again
        self._log_call(key, "ok", api_time, resp)
        rec = {
            "key": key,
            "text": resp.text,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "latency_s": round(api_time, 4),
        }
        self._cache[key] = rec
        self._append(self.cache_path, rec)
        return resp

    # ------------------------------------------------------------------ reporting

    def call_log_summary(self) -> dict:
        """Statistics over EVERY real API call ever logged (across days)."""
        rows = []
        if self.call_log_path.exists():
            with open(self.call_log_path, "r", encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
        total = len(rows)
        counts = {k: sum(r["outcome"] == k for r in rows) for k in ("ok", "invalid_output", "transient_error", "permanent_error")}
        replies = counts["ok"] + counts["invalid_output"]
        return {
            "total_api_calls": total,
            **counts,
            "valid_output_rate": round(counts["ok"] / replies, 4) if replies else None,
            "api_error_rate": round((counts["transient_error"] + counts["permanent_error"]) / total, 4) if total else None,
            "api_latencies_s": [r["latency_s"] for r in rows if r["outcome"] in ("ok", "invalid_output")],
        }