"""Phase 6: the routing pipeline. Everything built so far, joined together.

    validate -> mask personal data -> classify -> route
        classifier confident  -> decide immediately
        classifier unsure     -> LLM reviewer -> decide
        anything unsafe       -> human review queue (with a reason code)

Decision rules (hard-coded, the LLM cannot override them):
  * A comment is blocked only if the model calling it toxic is confident enough
    (guardrails.block_requires_human_if_confidence_below). Otherwise a human decides.
  * If the LLM cannot be used or trusted, the comment goes to a human. Never a guess.
  * Any unexpected failure goes to a human too. The pipeline does not crash on one bad comment.

Privacy: audit records never contain comment text. The review queue holds the
MASKED text only, because a human reviewer needs something to read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from moderation.guardrails import validate_input
from moderation.llm_reviewer import LLMReviewer
from moderation.masking import contains_pii, mask_pii
from moderation.storage import JsonlStore


class ResolutionError(Exception):
    """A human-review resolution could not be recorded. `code` says why."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code  # "not_found" | "already_resolved"


@dataclass
class Decision:
    comment_id: str
    decision: str  # allow | block | human_review
    label: str | None  # toxic | not_toxic | None when unknown
    source: str  # classifier | llm | input_check | human_queue
    path: list[str]
    classifier_prob: float | None = None
    llm_confidence: float | None = None
    llm_attempts: int = 0
    reason: str | None = None
    masked_text: str | None = field(default=None, repr=False)
    pii_masked: dict = field(default_factory=dict)


class ModerationPipeline:
    def __init__(
        self,
        score_fn: Callable[[str], float],
        cfg: dict,
        audit_path,
        queue_path,
        reviewer: LLMReviewer | None = None,
        model_version: str = "unknown",
        now: Callable[[], datetime] | None = None,
        human_decisions_path=None,
    ):
        guards = cfg["guardrails"]
        if not guards.get("pii_masking", True) or not guards.get("injection_detection", True):
            raise ValueError("PII masking and injection detection are mandatory and cannot be switched off")
        self.score_fn = score_fn
        self.cfg = cfg
        self.reviewer = reviewer
        self.low = cfg["routing"]["low_cutoff"]
        self.high = cfg["routing"]["high_cutoff"]
        self.block_min = guards["block_requires_human_if_confidence_below"]
        self.limits = cfg["input_limits"]
        self.model_version = model_version
        self.audit = JsonlStore(audit_path)
        self.queue = JsonlStore(queue_path)
        # Decisions made by human reviewers live in their own append-only log.
        self.human = JsonlStore(human_decisions_path or Path(queue_path).parent / "human_decisions.jsonl")
        self._now = now or (lambda: datetime.now(timezone.utc))

    # ------------------------------------------------------------------ build

    @classmethod
    def from_config(cls, cfg: dict, use_llm: bool = True, **kwargs) -> "ModerationPipeline":
        """Load the trained classifier and wire everything up from settings.yaml."""
        from moderation.classifier import load_model, predict_proba_toxic
        from moderation.config import ROOT
        from moderation.llm_factory import build_client

        model, meta = load_model(ROOT / cfg["paths"]["model_dir"])
        reviewer = LLMReviewer(build_client(cfg), cfg) if use_llm else None
        return cls(
            score_fn=lambda text: predict_proba_toxic(model, [text])[0],
            cfg=cfg,
            audit_path=ROOT / cfg["paths"]["audit_log"],
            queue_path=ROOT / cfg["paths"]["review_queue"],
            reviewer=reviewer,
            model_version=meta["model_version"],
            **kwargs,
        )

    # ------------------------------------------------------------------ main

    def moderate(self, comment_id: str, text) -> Decision:
        path = ["validate"]

        check = validate_input(text, self.limits["min_chars"], self.limits["max_chars"])
        if not check.ok:
            if check.reason == "too_short":  # nothing to moderate
                path.append("decide")
                return self._finish(Decision(comment_id, "allow", None, "input_check", path, reason="empty_input"))
            path.append("human_queue")
            return self._finish(
                Decision(comment_id, "human_review", None, "input_check", path, reason=f"invalid_input:{check.reason}")
            )

        path.append("mask")
        masked = mask_pii(text)
        base = dict(masked_text=masked.text, pii_masked=masked.counts)
        if contains_pii(masked.text):  # final privacy check; should never trigger
            path.append("human_queue")
            return self._finish(
                Decision(comment_id, "human_review", None, "human_queue", path, reason="pii_check_failed", **{**base, "masked_text": None})
            )

        path.append("classify")
        try:
            prob = float(self.score_fn(masked.text))
            if not math.isfinite(prob) or not 0.0 <= prob <= 1.0:
                raise ValueError("classifier returned an invalid probability")
        except Exception:
            path.append("human_queue")
            return self._finish(
                Decision(comment_id, "human_review", None, "human_queue", path, reason="classifier_error", **base)
            )

        # Confident: the fast model decides on its own.
        if prob <= self.low:
            return self._auto(comment_id, "not_toxic", 1 - prob, "classifier", path, prob, base)
        if prob >= self.high:
            return self._auto(comment_id, "toxic", prob, "classifier", path, prob, base)

        # Unsure: ask the LLM, if there is one.
        if self.reviewer is None:
            path.append("human_queue")
            return self._finish(
                Decision(comment_id, "human_review", None, "human_queue", path, classifier_prob=prob, reason="llm_unavailable", **base)
            )

        path.append("llm_review")
        outcome = self.reviewer.review(masked.text)
        if not outcome.ok:
            path.append("human_queue")
            return self._finish(
                Decision(
                    comment_id, "human_review", None, "human_queue", path,
                    classifier_prob=prob, llm_attempts=len(outcome.attempts), reason=outcome.reason, **base,
                )
            )
        v = outcome.verdict
        return self._auto(
            comment_id, v.label, v.confidence, "llm", path, prob, base,
            llm_confidence=v.confidence, llm_attempts=len(outcome.attempts),
        )

    def moderate_many(self, items) -> list[Decision]:
        """items: iterable of (comment_id, text)."""
        return [self.moderate(cid, text) for cid, text in items]

    def purge_old_records(self) -> dict:
        """Apply the retention period from the config to every log."""
        days = self.cfg["privacy"]["retention_days"]
        return {
            "audit_removed": self.audit.purge_older_than(days, self._now()),
            "queue_removed": self.queue.purge_older_than(days, self._now()),
            "human_decisions_removed": self.human.purge_older_than(days, self._now()),
        }

    # ------------------------------------------------------------------ human review

    def pending_review(self, limit: int | None = None) -> list[dict]:
        """Queue entries that no human has resolved yet, oldest first."""
        resolved = {r["comment_id"] for r in self.human.read_all()}
        items = [
            e
            for e in self.queue.read_all()
            if e.get("status", "pending") == "pending" and e["comment_id"] not in resolved
        ]
        return items[:limit] if limit else items

    def resolve(self, comment_id: str, decision: str, reviewer: str, note: str | None = None) -> dict:
        """Record a human reviewer's decision on a queued comment.

        The reviewer name and note are masked like any other text, so personal data
        typed into them never reaches the logs. A comment can be resolved only once.
        """
        if decision not in ("allow", "block"):
            raise ValueError("decision must be 'allow' or 'block'")
        entries = [e for e in self.queue.read_all() if e["comment_id"] == comment_id]
        if not entries:
            raise ResolutionError("not_found")
        if any(r["comment_id"] == comment_id for r in self.human.read_all()):
            raise ResolutionError("already_resolved")
        entry = entries[-1]
        record = {
            "timestamp": self._now().isoformat(),
            "comment_id": comment_id,
            "human_decision": decision,
            "reviewer": mask_pii(reviewer).text.strip()[:64],
            "note": mask_pii(note).text.strip()[:200] if note else None,
            "original_reason": entry.get("reason"),
            "classifier_prob": entry.get("classifier_prob"),
        }
        self.human.append(record)
        return record

    # ------------------------------------------------------------------ internal

    def _auto(self, comment_id, label, confidence, source, path, prob, base, llm_confidence=None, llm_attempts=0):
        """Turn a label + confidence into a decision, applying the block rule."""
        if label == "not_toxic":
            decision, reason = "allow", None
        elif confidence >= self.block_min:
            decision, reason = "block", None
        else:
            decision, reason = "human_review", "low_confidence_block"
        path.append("human_queue" if decision == "human_review" else "decide")
        return self._finish(
            Decision(
                comment_id, decision, label, source, path,
                classifier_prob=prob, llm_confidence=llm_confidence, llm_attempts=llm_attempts, reason=reason, **base,
            )
        )

    def _finish(self, d: Decision) -> Decision:
        """Write the audit record (no text) and, if needed, the review-queue entry."""
        stamp = self._now().isoformat()
        used_llm = "llm_review" in d.path
        self.audit.append(
            {
                "timestamp": stamp,
                "comment_id": d.comment_id,
                "decision": d.decision,
                "label": d.label,
                "source": d.source,
                "path": d.path,
                "classifier_prob": None if d.classifier_prob is None else round(d.classifier_prob, 6),
                "classifier_model_version": self.model_version,
                "llm_model": self.cfg["llm"]["model"] if used_llm else None,
                "llm_confidence": d.llm_confidence,
                "llm_attempts": d.llm_attempts,
                "reason": d.reason,
                "pii_masked": d.pii_masked,
                "cutoffs": {"low": self.low, "high": self.high, "block_min_confidence": self.block_min},
            }
        )
        if d.decision == "human_review":
            self.queue.append(
                {
                    "timestamp": stamp,
                    "comment_id": d.comment_id,
                    "reason": d.reason,
                    "classifier_prob": d.classifier_prob,
                    "masked_text": d.masked_text,
                    "status": "pending",
                }
            )
        return d