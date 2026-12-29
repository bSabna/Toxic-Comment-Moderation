"""Trajectory check: did each comment take a legal route through the pipeline?

Every decision records its `path`, the ordered steps it went through:

    validate -> mask -> classify -> decide                       (classifier was confident)
    validate -> mask -> classify -> llm_review -> decide         (LLM settled it)
    validate -> mask -> classify -> llm_review -> human_queue    (LLM could not, or low confidence)
    validate -> human_queue / validate -> decide                 (rejected at the input check)

`check_trajectory` compares an audit record with those rules and returns a list of
violation codes (empty list = clean). The evaluation harness (Phase 8) turns this
into the trajectory match rate.
"""

from __future__ import annotations

VALID_STEPS = {"validate", "mask", "classify", "llm_review", "decide", "human_queue"}


def check_trajectory(record: dict, low: float, high: float) -> list[str]:
    path = record.get("path") or []
    violations: list[str] = []

    if not path or path[0] != "validate":
        violations.append("missing_validate")
    if any(step not in VALID_STEPS for step in path):
        violations.append("unknown_step")
    if not path or path[-1] not in ("decide", "human_queue"):
        violations.append("missing_terminal")
    else:
        decision = record.get("decision")
        if path[-1] == "human_queue" and decision != "human_review":
            violations.append("terminal_decision_mismatch")
        if path[-1] == "decide" and decision not in ("allow", "block"):
            violations.append("terminal_decision_mismatch")

    def at(step):
        return path.index(step) if step in path else None

    mask_at, classify_at, llm_at = at("mask"), at("classify"), at("llm_review")

    if classify_at is not None and (mask_at is None or mask_at > classify_at):
        violations.append("classify_without_mask")
    if llm_at is not None and (mask_at is None or mask_at > llm_at):
        violations.append("llm_without_mask")  # the privacy-critical one
    if llm_at is not None and (classify_at is None or classify_at > llm_at):
        violations.append("llm_before_classify")

    prob = record.get("classifier_prob")
    if prob is not None:
        uncertain = low < prob < high
        if llm_at is not None and not uncertain:
            violations.append("llm_on_confident")
        if llm_at is None and uncertain and record.get("reason") not in ("llm_unavailable",):
            violations.append("llm_skipped_on_uncertain")
    return violations