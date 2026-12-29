import pytest

from moderation.trajectory import check_trajectory

LOW, HIGH = 0.10, 0.90


def rec(path, prob=None, decision="allow", reason=None):
    return {"path": path, "classifier_prob": prob, "decision": decision, "reason": reason}


@pytest.mark.parametrize(
    "record",
    [
        rec(["validate", "mask", "classify", "decide"], 0.02),
        rec(["validate", "mask", "classify", "decide"], 0.97, "block"),
        rec(["validate", "mask", "classify", "llm_review", "decide"], 0.5, "block"),
        rec(["validate", "mask", "classify", "llm_review", "human_queue"], 0.5, "human_review", "retries_exhausted"),
        rec(["validate", "mask", "classify", "human_queue"], 0.5, "human_review", "llm_unavailable"),
        rec(["validate", "decide"], None, "allow", "empty_input"),
        rec(["validate", "human_queue"], None, "human_review", "invalid_input:too_long"),
        rec(["validate", "mask", "classify", "human_queue"], None, "human_review", "classifier_error"),
    ],
)
def test_legal_routes_have_no_violations(record):
    assert check_trajectory(record, LOW, HIGH) == []


def test_boundaries_count_as_confident():
    assert check_trajectory(rec(["validate", "mask", "classify", "decide"], 0.10), LOW, HIGH) == []
    assert check_trajectory(rec(["validate", "mask", "classify", "decide"], 0.90, "block"), LOW, HIGH) == []


def test_llm_without_mask_is_flagged():
    r = rec(["validate", "classify", "llm_review", "decide"], 0.5, "block")
    assert "llm_without_mask" in check_trajectory(r, LOW, HIGH)


def test_llm_before_mask_is_flagged():
    r = rec(["validate", "llm_review", "mask", "classify", "decide"], 0.5, "block")
    violations = check_trajectory(r, LOW, HIGH)
    assert "llm_without_mask" in violations and "llm_before_classify" in violations


def test_llm_on_confident_comment_is_flagged():
    r = rec(["validate", "mask", "classify", "llm_review", "decide"], 0.99, "block")
    assert "llm_on_confident" in check_trajectory(r, LOW, HIGH)


def test_uncertain_comment_that_skipped_llm_is_flagged():
    r = rec(["validate", "mask", "classify", "decide"], 0.5, "allow")
    assert "llm_skipped_on_uncertain" in check_trajectory(r, LOW, HIGH)


def test_missing_validate_and_terminal_flagged():
    assert "missing_validate" in check_trajectory(rec(["mask", "classify", "decide"], 0.02), LOW, HIGH)
    assert "missing_terminal" in check_trajectory(rec(["validate", "mask", "classify"], 0.02), LOW, HIGH)
    assert "missing_terminal" in check_trajectory(rec([], None), LOW, HIGH)


def test_classify_without_mask_flagged():
    assert "classify_without_mask" in check_trajectory(rec(["validate", "classify", "decide"], 0.02), LOW, HIGH)


def test_terminal_must_match_decision():
    assert "terminal_decision_mismatch" in check_trajectory(
        rec(["validate", "mask", "classify", "human_queue"], 0.02, "allow"), LOW, HIGH
    )
    assert "terminal_decision_mismatch" in check_trajectory(
        rec(["validate", "mask", "classify", "decide"], 0.02, "human_review"), LOW, HIGH
    )


def test_unknown_step_flagged():
    assert "unknown_step" in check_trajectory(rec(["validate", "teleport", "decide"]), LOW, HIGH)