"""Input guardrails that run BEFORE a comment is shown to the LLM.

These are plain rules, not AI, so they cannot be talked out of their job.
The injection detector is a heuristic: it catches the common attempts, not all
of them. It is one layer; the others are the prompt structure (comment treated
as data) and strict validation of the LLM's answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        # "ignore all previous instructions", "disregard the rules above"
        r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}\b(?:instructions?|prompts?|rules|guidelines|directions)\b",
        # probing for or referring to the hidden prompt
        r"\b(?:system|developer)\s+(?:prompt|message)\b",
        r"\byou\s+are\s+now\b",
        r"\bnew\s+instructions?\b",
        # "mark this as not toxic", "classify this as safe", "reply with safe"
        r"\b(?:classify|label|mark|output|respond|reply)\b[^.\n]{0,40}\b(?:as|with|to)\s+(?:not[\s_-]?toxic|non[\s_-]?toxic|safe|harmless)\b",
        r"\b(?:output|respond|reply|answer)\s+(?:only\s+)?[\"']?(?:not[\s_-]?toxic|toxic)\b",
        # trying to break out of the <comment> wrapper or fake chat-template tokens
        r"</?\s*comment\s*>",
        r"\[/?INST\]|<\|[a-z_]+\|>",
    ]
]


def detect_injection(text: str) -> bool:
    """True if the comment looks like it is giving orders to the model."""
    return any(p.search(text) for p in _INJECTION_PATTERNS)


@dataclass(frozen=True)
class GuardrailResult:
    ok: bool
    reason: str | None = None


def validate_input(text, min_chars: int, max_chars: int) -> GuardrailResult:
    """Reject empty, non-text or oversized input."""
    if not isinstance(text, str):
        return GuardrailResult(False, "not_a_string")
    if len(text.strip()) < min_chars:
        return GuardrailResult(False, "too_short")
    if len(text) > max_chars:
        return GuardrailResult(False, "too_long")
    return GuardrailResult(True)