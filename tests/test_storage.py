from datetime import datetime, timedelta, timezone

import pytest

from moderation.storage import AUDIT_FIELDS, JsonlStore, audit_completeness

NOW = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)


def test_append_and_read_roundtrip(tmp_path):
    store = JsonlStore(tmp_path / "sub" / "log.jsonl")  # parent folder is created
    store.append({"a": 1})
    store.append({"b": "ünï"})
    assert store.read_all() == [{"a": 1}, {"b": "ünï"}]


def test_reading_a_missing_file_gives_empty_list(tmp_path):
    assert JsonlStore(tmp_path / "none.jsonl").read_all() == []


def test_corrupted_line_fails_loudly(tmp_path):
    store = JsonlStore(tmp_path / "log.jsonl")
    store.append({"ok": 1})
    with open(store.path, "a", encoding="utf-8") as fh:
        fh.write("{broken\n")
    with pytest.raises(ValueError, match="line 2"):
        store.read_all()


def test_purge_removes_only_old_records(tmp_path):
    store = JsonlStore(tmp_path / "log.jsonl")
    store.append({"id": "old", "timestamp": (NOW - timedelta(days=45)).isoformat()})
    store.append({"id": "fresh", "timestamp": (NOW - timedelta(days=5)).isoformat()})
    store.append({"id": "naive", "timestamp": (NOW - timedelta(days=60)).replace(tzinfo=None).isoformat()})
    store.append({"id": "undated"})
    store.append({"id": "garbage-time", "timestamp": "not a time"})
    removed = store.purge_older_than(30, NOW)
    assert removed == 2  # "old" and "naive" (treated as UTC)
    assert [r["id"] for r in store.read_all()] == ["fresh", "undated", "garbage-time"]


def test_purge_with_nothing_old_leaves_file_untouched(tmp_path):
    store = JsonlStore(tmp_path / "log.jsonl")
    store.append({"timestamp": NOW.isoformat()})
    before = store.path.read_text()
    assert store.purge_older_than(30, NOW) == 0
    assert store.path.read_text() == before


def test_audit_completeness():
    complete = {f: None for f in AUDIT_FIELDS}
    missing = {f: None for f in AUDIT_FIELDS if f != "path"}
    assert audit_completeness([complete, complete]) == 1.0
    assert audit_completeness([complete, missing]) == 0.5
    assert audit_completeness([]) == 1.0