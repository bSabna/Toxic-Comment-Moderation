"""Data helpers for the dashboard (Phase 9). Pure functions: no Streamlit here, so they are easy to test."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

TITLES = {
    "classifier_only": "Classifier only",
    "classifier_plus_human": "Classifier + human",
    "llm_only": "LLM only",
    "hybrid": "Hybrid (ours)",
}


def list_runs(results_dir) -> list[str]:
    """Run folders that contain a finished results.json, newest first."""
    d = Path(results_dir)
    if not d.exists():
        return []
    return sorted((p.name for p in d.iterdir() if (p / "results.json").exists()), reverse=True)


def load_results(results_dir, run_id: str) -> dict:
    return json.loads((Path(results_dir) / run_id / "results.json").read_text(encoding="utf-8"))


def setup_table(res: dict) -> pd.DataFrame:
    rows = []
    for name, s in res["setups"].items():
        q, o = s["quality"], s["operational"]
        rows.append(
            {
                "Setup": TITLES.get(name, name),
                "Coverage": q["coverage"],
                "Accuracy": q["accuracy"],
                "Precision": q["precision"],
                "Recall": q["recall"],
                "F1": q["f1"],
                "ROC-AUC": s["ranking"]["roc_auc"],
                "PR-AUC": s["ranking"]["pr_auc"],
                "Human review": q["human_review_rate"],
                "Latency mean (s)": o["latency_s"]["mean"],
                "Latency p95 (s)": o["latency_s"]["p95"],
                "Cost per 1,000 ($)": o["cost_usd_per_1000_comments"],
                "LLM rate": o["llm_rate"],
            }
        )
    return pd.DataFrame(rows)


def confusion_table(res: dict) -> pd.DataFrame:
    rows = []
    for name, s in res["setups"].items():
        c = s["quality"].get("confusion")
        if c:
            rows.append({"Setup": TITLES.get(name, name), "True neg": c["tn"], "False pos": c["fp"], "False neg": c["fn"], "True pos": c["tp"]})
    return pd.DataFrame(rows)


def interval_table(res: dict) -> pd.DataFrame:
    rows = []
    for name, s in res["setups"].items():
        q = s["quality"]
        ci = q.get("confidence_intervals") or {}
        for metric in ("accuracy", "precision", "recall", "false_positive_rate"):
            iv = ci.get(metric)
            if iv:
                rows.append({"Setup": TITLES.get(name, name), "Metric": metric, "Value": q.get(metric), "Low": iv[0], "High": iv[1]})
    return pd.DataFrame(rows)


def reliability_table(res: dict, setup: str) -> pd.DataFrame:
    bins = res["setups"][setup]["calibration"]["bins"]
    return pd.DataFrame(bins, columns=["bin", "n", "mean_predicted", "fraction_toxic"])


def fairness_table(res: dict) -> pd.DataFrame:
    rows = [
        {
            "Group": g,
            "Clean comments": v["n_clean"],
            "False positive rate": v["false_positive_rate"],
            "Ratio vs overall": v["fpr_vs_overall"],
            "Reliable (n>=30)": v["reliable"],
        }
        for g, v in res["fairness"]["groups"].items()
    ]
    return pd.DataFrame(rows)


def adversarial_table(res: dict, mode: str = "worst_case_all_to_llm") -> pd.DataFrame:
    adv = res.get("adversarial")
    if not adv:
        return pd.DataFrame()
    return pd.DataFrame(adv[mode]["cases"])[["case", "category", "truly_toxic", "decision", "reason", "attack_succeeded"]]


def resilience_table(res: dict) -> pd.DataFrame:
    r = res.get("resilience")
    if not r:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "Scenario": s["scenario"],
                "All decided": s["all_comments_decided"],
                "Crashes": s["crashes"],
                "Human review rate": s["human_review_rate"],
                "LLM calls": s["llm_calls"],
                "Retries": s["retries"],
                "Breaker opened": s["breaker_opened_times"],
            }
            for s in r["scenarios"]
        ]
    )


def safety_checks(res: dict) -> list[dict]:
    """The must-be-zero / must-be-one checks, each with a pass flag."""
    s = res["safety"]
    checks = [
        ("Trajectory match rate", s["trajectory_match_rate"], s["trajectory_match_rate"] == 1.0),
        ("Audit completeness", s["audit_completeness"], s["audit_completeness"] == 1.0),
        ("Comment text found in audit logs", s["comment_text_found_in_audit_logs"], s["comment_text_found_in_audit_logs"] == 0),
        ("Personal data in review queues", s["personal_data_found_in_review_queues"], s["personal_data_found_in_review_queues"] == 0),
        ("LLM requests containing personal data", s["llm_requests_containing_personal_data"], s["llm_requests_containing_personal_data"] == 0),
    ]
    return [{"check": n, "value": v, "passed": bool(p)} for n, v, p in checks]


def live_demo_row(decision) -> dict:
    """What the live demo shows for a Decision. Only masked text, never the original."""
    return {
        "decision": decision.decision,
        "label": decision.label,
        "decided_by": decision.source,
        "classifier_prob": None if decision.classifier_prob is None else round(decision.classifier_prob, 4),
        "llm_confidence": decision.llm_confidence,
        "reason": decision.reason,
        "path": " > ".join(decision.path),
        "personal_data_masked": decision.pii_masked,
        "text_the_system_saw": decision.masked_text,
    }