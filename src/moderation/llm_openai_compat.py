"""Adapter for any OpenAI-compatible chat API: Groq, OpenAI, a local Ollama, and others.

It talks to the API directly with httpx, so there is no heavy framework and every
error is under our control. Errors are translated into the two kinds the reviewer
understands: transient (worth retrying) and permanent (not worth retrying).

Free plans have tight request limits, so the client can space calls out
(`min_interval_seconds`) instead of hammering the API and collecting 429 errors.
"""

from __future__ import annotations

import os
import time
from typing import Callable

import httpx

from moderation.llm_reviewer import LLMResponse, PermanentLLMError, TransientLLMError


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        max_output_tokens: int = 1024,
        reasoning_effort: str | None = None,
        min_interval_seconds: float = 0.0,
        require_key: bool = True,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self.min_interval_seconds = min_interval_seconds
        self._api_key = api_key or os.environ.get("LLM_API_KEY")
        if require_key and not self._api_key:
            raise PermanentLLMError("LLM_API_KEY is not set (put it in your .env file)")
        self._http = http_client or httpx.Client()
        self._sleep = sleep
        self._clock = clock
        self._last_call: float | None = None
        self.last_request_seconds: float = 0.0  # pure API time of the latest call (no throttle wait)

    def _throttle(self) -> None:
        if self.min_interval_seconds > 0 and self._last_call is not None:
            wait = self.min_interval_seconds - (self._clock() - self._last_call)
            if wait > 0:
                self._sleep(wait)
        self._last_call = self._clock()

    def complete(self, system: str, user: str, timeout: float) -> LLMResponse:
        self._throttle()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_completion_tokens": self.max_output_tokens,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        started = self._clock()
        try:
            resp = self._http.post(self.url, json=payload, headers=headers, timeout=timeout)
        except httpx.TimeoutException as exc:
            self.last_request_seconds = self._clock() - started
            raise TransientLLMError("timeout") from exc
        except httpx.TransportError as exc:
            self.last_request_seconds = self._clock() - started
            raise TransientLLMError("connection error") from exc
        self.last_request_seconds = self._clock() - started

        code = resp.status_code
        # Only the status code goes into errors: bodies can echo request content.
        if code in (408, 409, 429) or code >= 500:
            raise TransientLLMError(f"HTTP {code}")
        if code >= 400:
            raise PermanentLLMError(f"HTTP {code}")

        try:
            data = resp.json()
            text = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise TransientLLMError("malformed response") from exc

        return LLMResponse(
            text=text,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
        )