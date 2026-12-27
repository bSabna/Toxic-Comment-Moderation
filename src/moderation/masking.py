"""Phase 3: PII masking.

Every comment goes through `mask_pii` before anything else touches it
(classifier, LLM, logs). Personal details are replaced with tags such as
[EMAIL], so private data never leaves the system.

Known trade-off: privacy comes first, so very long digit strings (13+ digits,
e.g. a big view count) are masked as [CARD]. Over-masking is the safe error;
it costs a little classifier signal, never a leak.

Order matters: URLs first (they can contain '@' or digits), then emails,
IP addresses, card numbers, phone numbers, and finally @usernames.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# (tag, compiled pattern), applied in this order.
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("URL", re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")),
    ("EMAIL", re.compile(r"(?i)\b[a-z0-9._%+-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}\b")),
    ("IP", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
    # 13-19 digits, optionally separated by single spaces or dashes
    ("CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b")),
    # international or local phone numbers: needs 9-15 digits overall
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?\d{3,4}[\s.-]?\d{3,4}(?!\w)")),
    ("USER", re.compile(r"(?<!\w)@[A-Za-z0-9_.]{2,30}")),
]


@dataclass
class MaskResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def _digit_count(s: str) -> int:
    return sum(ch.isdigit() for ch in s)


def mask_pii(text: str) -> MaskResult:
    """Return the masked text plus how many items of each type were masked."""
    if text is None:
        raise ValueError("text must be a string, got None")
    counts: dict[str, int] = {}
    masked = text

    for tag, pattern in _PATTERNS:

        def repl(match: re.Match, tag=tag) -> str:
            found = match.group(0)
            # Guard against false positives: bare short numbers, years, scores.
            if tag == "PHONE" and not 9 <= _digit_count(found) <= 15:
                return found
            # A run of 4-digit groups ("2020 2021 2022") is years, not a phone.
            if tag == "PHONE" and re.fullmatch(r"\d{4}(?:\s\d{4})+", found):
                return found
            if tag == "CARD" and not 13 <= _digit_count(found) <= 19:
                return found
            counts[tag] = counts.get(tag, 0) + 1
            return f"[{tag}]"

        masked = pattern.sub(repl, masked)

    return MaskResult(text=masked, counts=counts)


def contains_pii(text: str) -> bool:
    """Final privacy guardrail: True if anything still looks like PII.

    Used before logging or calling the LLM. Masked tags like [EMAIL] do not
    match any pattern, so already-masked text passes.
    """
    return mask_pii(text).total > 0