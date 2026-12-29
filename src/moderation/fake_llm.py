"""A scripted stand-in for a real LLM, used by tests and later by the evaluation harness.

Give it a list of things to return, in order. Each item can be:
  * a string        -> returned as the model's text
  * an LLMResponse  -> returned as is
  * an Exception    -> raised (use TransientLLMError / PermanentLLMError)
"""

from __future__ import annotations

import json

from moderation.llm_reviewer import LLMResponse


def verdict_json(label: str = "toxic", confidence: float = 0.9, reason: str = "test reason") -> str:
    return json.dumps({"label": label, "confidence": confidence, "reason": reason})


class FakeLLM:
    def __init__(self, script=None, default=None):
        self.script = list(script or [])
        self.default = default
        self.calls: list[str] = []  # the user messages that were sent

    def complete(self, system: str, user: str, timeout: float) -> LLMResponse:
        self.calls.append(user)
        if self.script:
            item = self.script.pop(0)
        elif self.default is not None:
            item = self.default
        else:
            raise AssertionError("FakeLLM script is empty and no default was given")
        if isinstance(item, Exception):
            raise item
        if isinstance(item, LLMResponse):
            return item
        return LLMResponse(text=item, input_tokens=100, output_tokens=20)