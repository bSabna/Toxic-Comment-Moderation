"""Append-only JSON Lines files for the audit log and the human review queue.

One JSON record per line. Easy to read, easy to grep, easy to load into pandas.
Retention: `purge_older_than` deletes records older than the retention period
set in config/settings.yaml (privacy.retention_days).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Every audit record must carry all of these keys (values may be None).
AUDIT_FIELDS = (
    "timestamp",
    "comment_id",
    "decision",
    "label",
    "source",
    "path",
    "classifier_prob",
    "classifier_model_version",
    "llm_model",
    "llm_confidence",
    "llm_attempts",
    "reason",
    "pii_masked",
    "cutoffs",
)


def audit_completeness(records: list[dict]) -> float:
    """Share of records that contain every required audit field (1.0 = all complete)."""
    if not records:
        return 1.0
    complete = sum(all(f in r for f in AUDIT_FIELDS) for r in records)
    return complete / len(records)


def _parse_time(value) -> datetime | None:
    try:
        ts = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


class JsonlStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read_all(self) -> list[dict]:
        if not self.path.exists():
            return []
        records = []
        with open(self.path, "r", encoding="utf-8") as fh:
            for number, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{self.path.name} line {number} is corrupted") from exc
        return records

    def purge_older_than(self, days: int, now: datetime | None = None) -> int:
        """Delete records older than `days`. Returns how many were removed.

        Records with a missing or unreadable timestamp are kept (never delete what
        we cannot date).
        """
        cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=days)
        kept, removed = [], 0
        for record in self.read_all():
            ts = _parse_time(record.get("timestamp"))
            if ts is not None and ts < cutoff:
                removed += 1
            else:
                kept.append(record)
        if removed:
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                for record in kept:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            os.replace(tmp, self.path)
        return removed