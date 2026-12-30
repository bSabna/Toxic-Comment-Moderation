import json

import pytest

from moderation.pipeline import ResolutionError

from test_pipeline import NOW, build  # noqa: F401  (shared test helper)


def queued(tmp_path, texts=("one borderline", "two borderline")):
    """A pipeline with no LLM, so every unsure comment lands in the human queue."""
    p, _ = build(tmp_path, 0.5, with_llm=False)
    for i, text in enumerate(texts, start=1):
        p.moderate(f"c{i}", text)
    return p


def test_pending_lists_queued_comments_oldest_first(tmp_path):
    p = queued(tmp_path)
    assert [e["comment_id"] for e in p.pending_review()] == ["c1", "c2"]
    assert [e["comment_id"] for e in p.pending_review(limit=1)] == ["c1"]


def test_resolving_removes_it_from_pending_and_logs_the_decision(tmp_path):
    p = queued(tmp_path)
    record = p.resolve("c1", "block", "Dana", "clearly abusive")
    assert record["human_decision"] == "block" and record["original_reason"] == "llm_unavailable"
    assert [e["comment_id"] for e in p.pending_review()] == ["c2"]
    saved = p.human.read_all()
    assert saved == [record]
    assert saved[0]["timestamp"] == NOW.isoformat()


def test_a_comment_can_only_be_resolved_once(tmp_path):
    p = queued(tmp_path)
    p.resolve("c1", "allow", "Dana")
    with pytest.raises(ResolutionError) as exc:
        p.resolve("c1", "block", "Sam")
    assert exc.value.code == "already_resolved"


def test_unknown_comment_cannot_be_resolved(tmp_path):
    p = queued(tmp_path)
    with pytest.raises(ResolutionError) as exc:
        p.resolve("nope", "allow", "Dana")
    assert exc.value.code == "not_found"


def test_bad_decision_is_rejected(tmp_path):
    p = queued(tmp_path)
    with pytest.raises(ValueError):
        p.resolve("c1", "maybe", "Dana")


def test_reviewer_and_note_are_masked(tmp_path):
    p = queued(tmp_path)
    record = p.resolve("c1", "allow", "dana@corp.com", "call me on 555-123-4567")
    assert record["reviewer"] == "[EMAIL]"
    assert record["note"] == "call me on [PHONE]"
    text = (tmp_path / "human_decisions.jsonl").read_text()
    assert "dana@corp.com" not in text and "555-123-4567" not in text


def test_human_decisions_file_is_json_lines_next_to_the_queue(tmp_path):
    p = queued(tmp_path)
    p.resolve("c2", "block", "Dana")
    lines = (tmp_path / "human_decisions.jsonl").read_text().strip().splitlines()
    assert json.loads(lines[0])["comment_id"] == "c2"


def test_retention_also_covers_human_decisions(tmp_path):
    p = queued(tmp_path)
    p.human.append({"comment_id": "ancient", "timestamp": "2020-01-01T00:00:00+00:00"})
    assert p.purge_old_records()["human_decisions_removed"] == 1