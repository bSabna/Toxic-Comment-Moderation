"""Adapter that lets the reviewer talk to Claude through the Anthropic SDK.

The SDK's own automatic retries are switched off (max_retries=0) so that OUR
retry limit, backoff, circuit breaker and call cap are the only ones in play.
Errors are translated into the two kinds the reviewer understands:
transient (worth retrying) and permanent (not worth retrying).
"""

from __future__ import annotations

import os

from moderation.llm_reviewer import LLMResponse, PermanentLLMError, TransientLLMError


class AnthropicClient:
    def __init__(self, model: str, api_key: str | None = None, max_tokens: int = 200, sdk_client=None):
        self.model = model
        self.max_tokens = max_tokens
        if sdk_client is None:
            import anthropic

            api_key = api_key or os.environ.get("LLM_API_KEY")
            if not api_key:
                raise PermanentLLMError("LLM_API_KEY is not set (put it in your .env file)")
            sdk_client = anthropic.Anthropic(api_key=api_key, max_retries=0)
        self._client = sdk_client

    def complete(self, system: str, user: str, timeout: float) -> LLMResponse:
        import anthropic

        try:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                timeout=timeout,
            )
        except anthropic.APITimeoutError as exc:  # must come before APIConnectionError
            raise TransientLLMError("timeout") from exc
        except anthropic.APIConnectionError as exc:
            raise TransientLLMError("connection error") from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code in (408, 409, 429) or exc.status_code >= 500:
                raise TransientLLMError(f"HTTP {exc.status_code}") from exc
            raise PermanentLLMError(f"HTTP {exc.status_code}") from exc

        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=text,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
        )