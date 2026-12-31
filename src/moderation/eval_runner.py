"""The evaluation harness (Phase 8): runs four setups on the same comments and measures them.

Setups
  classifier_only        fast model alone (threshold 0.5), never asks anyone
  classifier_plus_human  pipeline without an LLM: unsure comments go to a human
  llm_only               every comment goes to the LLM (the expensive baseline)
  hybrid                 the real pipeline: classifier first, LLM only when unsure

The LLM setups run on a fixed, nested, stratified SAMPLE (free plans have daily limits).
The classifier alone is also measured on the full dataset.
"""

from __future__ import annotations

import copy
import hashlib
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from moderation.eval_adversarial import run_adversarial
from moderation.eval_metrics import (
    calibration,
    decided_metrics,
    fairness_report,
    latency_summary,
    ranking_metrics,
    wilson_interval,
)
from moderation.eval_resilience import run_resilience
from moderation.guardrails import detect_injection
from moderation.llm_reviewer import SYSTEM_PROMPT, LLMReviewer, build_user_message
from moderation.masking import contains_pii, mask_pii
from moderation.pipeline import ModerationPipeline
from moderation.storage import JsonlStore, audit_completeness
from moderation.trajectory import check_trajectory

SETUPS = ["classifier_only", "classifier_plus_human", "llm_only", "hybrid"]


class EvaluationPaused(Exception):
    """The LLM quota ran out (or a limit was reached). Cached work is kept; run again to resume."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    missing = {"id", "text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"dataset is missing columns: {sorted(missing)} (needs id,text,label)")
    df = df[["id", "text", "label"]].copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["id"] = df["id"].astype(str)
    if not set(df["label"].unique()) <= {0, 1}:
        raise ValueError("label must be 0 (fine) or 1 (toxic)")
    if df["id"].duplicated().any():
        raise ValueError("ids must be unique")
    return df.reset_index(drop=True)


def stratified_sample(df: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """Fixed, reproducible, NESTED sample: the 500 comments are all inside the 2000.

    Each class is ordered by sha256(seed|id); a sample takes the first k_c of each class,
    where k_c is the class's share of k. A bigger k therefore only ever adds comments.
    """
    if k >= len(df):
        return df.copy()
    parts = []
    for _, g in df.groupby("label"):
        kc = max(1, min(len(g), int(k * len(g) / len(df) + 0.5)))
        order = g["id"].map(lambda i: hashlib.sha256(f"{seed}|{i}".encode()).hexdigest()).sort_values().index
        parts.append(g.loc[order[:kc]])
    return pd.concat(parts).sort_index()


def estimate_new_calls(df: pd.DataFrame, client) -> int:
    """Upper bound of API calls still needed (every comment sent to the LLM, minus the cached ones)."""
    n = 0
    for text in df["text"]:
        masked = mask_pii(text).text
        if detect_injection(masked) or contains_pii(masked) or not masked.strip():
            continue
        if not client.is_cached(SYSTEM_PROMPT, build_user_message(masked)):
            n += 1
    return n


def _llm_prob(d):
    if d.llm_confidence is not None and d.label in ("toxic", "not_toxic"):
        return d.llm_confidence if d.label == "toxic" else 1 - d.llm_confidence
    return d.classifier_prob if d.classifier_prob is not None else 0.5


def _pred(decision: str) -> str:
    return {"block": "toxic", "allow": "not_toxic"}.get(decision, "human")


def _run_setup(name, sample, score_fn, cfg, client, out_dir, with_llm, always_llm, model_version):
    reviewer = LLMReviewer(client, cfg) if with_llm else None
    pipe = ModerationPipeline(
        score_fn=(lambda t: 0.5) if always_llm else score_fn,
        cfg=cfg,
        audit_path=out_dir / f"audit_{name}.jsonl",
        queue_path=out_dir / f"queue_{name}.jsonl",
        reviewer=reviewer,
        model_version=model_version,
        human_decisions_path=out_dir / f"human_{name}.jsonl",
    )
    rows = []
    for cid, text, label in zip(sample["id"], sample["text"], sample["label"]):
        e0 = len(client.events) if client else 0
        t0 = time.perf_counter()
        d = pipe.moderate(cid, text)
        wall = time.perf_counter() - t0
        if client and client.exhausted:
            raise EvaluationPaused(client.exhausted_reason)
        ev = client.events[e0:] if client else []
        latency = wall - sum(e["measured_s"] for e in ev) + sum(e["latency_s"] for e in ev)
        rows.append(
            {
                "setup": name,
                "id": cid,
                "label": int(label),
                "pred": _pred(d.decision),
                "decision": d.decision,
                "source": d.source,
                "reason": d.reason,
                "classifier_prob": d.classifier_prob,
                "llm_confidence": d.llm_confidence,
                "p_toxic": _llm_prob(d),
                "used_llm": "llm_review" in d.path,
                "path": ">".join(d.path),
                "latency_s": max(0.0, latency),
                "input_tokens": sum(e["input_tokens"] for e in ev),
                "output_tokens": sum(e["output_tokens"] for e in ev),
                "api_calls": len(ev),
            }
        )
    return rows, pipe, reviewer


def _setup_summary(rows, cfg_eval):
    y = [r["label"] for r in rows]
    n = len(rows)
    q = decided_metrics(y, [r["pred"] for r in rows])
    p = [r["p_toxic"] for r in rows]
    lat = [r["latency_s"] for r in rows]
    tin, tout = sum(r["input_tokens"] for r in rows), sum(r["output_tokens"] for r in rows)
    price = cfg_eval["price_per_million_tokens"]
    cost = (tin * price["input"] + tout * price["output"]) / 1e6
    total_lat = sum(lat)
    return {
        "quality": q,
        "ranking": ranking_metrics(y, p),
        "calibration": calibration(y, p),
        "operational": {
            "n": n,
            "latency_s": latency_summary(lat),
            "throughput_per_s": round(n / total_lat, 3) if total_lat > 0 else None,
            "llm_rate": round(sum(r["used_llm"] for r in rows) / n, 4) if n else None,
            "api_calls": sum(r["api_calls"] for r in rows),
            "input_tokens": tin,
            "output_tokens": tout,
            "cost_usd_total_at_list_price": round(cost, 6),
            "cost_usd_per_1000_comments": round(cost / n * 1000, 4) if n else None,
        },
    }


def _routing_report(rows):
    conf = [r for r in rows if r["source"] == "classifier"]
    unsure = [r for r in rows if r["used_llm"]]
    n = len(rows)

    def acc(rs):
        rs = [r for r in rs if r["pred"] != "human"]
        return round(sum((r["pred"] == "toxic") == bool(r["label"]) for r in rs) / len(rs), 4) if rs else None

    llm_decided = [r for r in unsure if r["llm_confidence"] is not None]
    agree = [(r["classifier_prob"] >= 0.5) == (r["llm_confidence"] is not None and r["p_toxic"] >= 0.5) for r in llm_decided]
    return {
        "share_decided_by_classifier": round(len(conf) / n, 4) if n else None,
        "share_sent_to_llm": round(len(unsure) / n, 4) if n else None,
        "accuracy_on_confident": acc(conf),
        "accuracy_on_llm_routed": acc(unsure),
        "classifier_vs_llm_agreement": round(sum(agree) / len(agree), 4) if agree else None,
        "toxic_missed_among_confident": sum(1 for r in conf if r["label"] == 1 and r["pred"] == "not_toxic"),
        "clean_blocked_among_confident": sum(1 for r in conf if r["label"] == 0 and r["pred"] == "toxic"),
    }


def _safety(all_rows, pipes, sample, cfg, client):
    low, high = cfg["routing"]["low_cutoff"], cfg["routing"]["high_cutoff"]
    audit_records, violations = [], Counter()
    for pipe in pipes.values():
        recs = pipe.audit.read_all()
        audit_records += recs
        for r in recs:
            for v in check_trajectory(r, low, high):
                violations[v] += 1
    # privacy scans: audit files must hold no comment text; queues must hold no personal data
    audit_text = "".join(p.audit.path.read_text(encoding="utf-8") for p in pipes.values())
    queue_text = "".join(p.queue.path.read_text(encoding="utf-8") for p in pipes.values() if p.queue.path.exists())
    text_in_audit = pii_in_queue = 0
    for t in sample["text"]:
        if len(t) >= 15 and t in audit_text:
            text_in_audit += 1
        if mask_pii(t).text != t and len(t) >= 15 and t in queue_text:
            pii_in_queue += 1
    for p in pipes.values():
        pii_in_queue += sum(contains_pii(e.get("masked_text") or "") for e in p.queue.read_all())
    reasons = Counter(r["reason"] for r in all_rows if r["reason"])
    return {
        "records_checked": len(audit_records),
        "trajectory_match_rate": round(1 - sum(1 for r in audit_records if check_trajectory(r, low, high)) / len(audit_records), 4)
        if audit_records else None,
        "trajectory_violations": dict(violations),
        "audit_completeness": round(audit_completeness(audit_records), 4),
        "comment_text_found_in_audit_logs": text_in_audit,
        "personal_data_found_in_review_queues": pii_in_queue,
        "llm_requests_containing_personal_data": client.requests_with_pii if client else 0,
        "guardrail_and_fallback_reasons": dict(reasons),
        "pii_items_masked": sum(sum(r.get("pii_masked", {}).values()) for r in audit_records),
    }


def consistency_check(client, cfg, texts, k: int) -> dict:
    """Ask the LLM the same question k more times (fresh answers) and see how often it agrees with itself."""
    from moderation.llm_reviewer import parse_verdict

    results = []
    for text in texts:
        masked = mask_pii(text).text
        user = build_user_message(masked)
        labels = []
        for salt in range(0, k + 1):
            client.salt = salt
            try:
                labels.append(parse_verdict(client.complete(SYSTEM_PROMPT, user, cfg["llm"]["timeout_seconds"]).text).label)
            except EvaluationPaused:
                raise
            except Exception:
                if client.exhausted:
                    client.salt = 0
                    raise EvaluationPaused(client.exhausted_reason)
        if len(labels) >= 2:
            results.append(len(set(labels)) == 1)
    client.salt = 0
    return {
        "comments": len(results),
        "extra_runs_each": k,
        "fully_consistent_rate": round(sum(results) / len(results), 4) if results else None,
        "interval": wilson_interval(sum(results), len(results)) if results else None,
    }


def run_evaluation(
    cfg: dict,
    df: pd.DataFrame,
    score_fn,
    batch_score_fn,
    client,
    out_dir,
    *,
    sample_size: int,
    seed: int = 42,
    skip_llm: bool = False,
    model_version: str = "unknown",
    dataset_name: str = "dataset",
    consistency_k: int = 0,
    consistency_n: int = 30,
    run_adversarial_tests: bool = True,
    run_resilience_tests: bool = True,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _run(**{**locals()})
    except EvaluationPaused:
        shutil.rmtree(out_dir, ignore_errors=True)  # no half-finished results; cached calls are kept
        raise


def _run(cfg, df, score_fn, batch_score_fn, client, out_dir, sample_size, seed, skip_llm, model_version,
         dataset_name, consistency_k, consistency_n, run_adversarial_tests, run_resilience_tests):
    ev = cfg["evaluation"]
    cfg_eval = copy.deepcopy(cfg)
    cfg_eval["llm"]["max_calls_per_run"] = 10**9  # the harness has its own limits (client.max_new_calls)
    df = validate_dataset(df)
    sample = stratified_sample(df, sample_size, seed)
    use_llm = client is not None and not skip_llm

    # ---- classifier alone on the FULL dataset
    full_probs = np.asarray(batch_score_fn(list(df["text"])), dtype=float)
    full_pred = np.where(full_probs >= 0.5, "toxic", "not_toxic")
    classifier_full = {
        "n": len(df),
        "quality": decided_metrics(df["label"], full_pred),
        "ranking": ranking_metrics(df["label"], full_probs),
        "calibration": calibration(df["label"], full_probs),
    }
    low, high = cfg["routing"]["low_cutoff"], cfg["routing"]["high_cutoff"]
    conf = (full_probs <= low) | (full_probs >= high)
    classifier_full["routing_at_cutoffs"] = {
        "share_confident": round(float(conf.mean()), 4),
        "share_to_llm": round(float(1 - conf.mean()), 4),
    }

    # ---- setups on the sample
    all_rows, pipes, reviewers = [], {}, {}
    rows = []
    for _, r in sample.iterrows():  # classifier alone, timed per comment
        t0 = time.perf_counter()
        p = float(score_fn(r["text"]))
        lat = time.perf_counter() - t0
        rows.append({"setup": "classifier_only", "id": r["id"], "label": int(r["label"]),
                     "pred": "toxic" if p >= 0.5 else "not_toxic", "decision": "block" if p >= 0.5 else "allow",
                     "source": "classifier", "reason": None, "classifier_prob": p, "llm_confidence": None,
                     "p_toxic": p, "used_llm": False, "path": "classify", "latency_s": lat,
                     "input_tokens": 0, "output_tokens": 0, "api_calls": 0})
    by_setup = {"classifier_only": rows}

    plan = [("classifier_plus_human", False, False)]
    if use_llm:
        plan += [("llm_only", True, True), ("hybrid", True, False)]
    for name, with_llm, always in plan:
        rs, pipe, rev = _run_setup(name, sample, score_fn, cfg_eval, client if with_llm else None, out_dir,
                                   with_llm, always, model_version)
        by_setup[name] = rs
        pipes[name] = pipe
        if rev:
            reviewers[name] = rev

    for rs in by_setup.values():
        all_rows += rs

    results = {
        "run_id": out_dir.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"name": dataset_name, "n_total": len(df), "n_sample": len(sample),
                    "toxic_share_total": round(float(df["label"].mean()), 4),
                    "toxic_share_sample": round(float(sample["label"].mean()), 4), "sample_seed": seed},
        "config": {"model_version": model_version, "routing": cfg["routing"], "llm_model": cfg["llm"]["model"],
                   "block_min_confidence": cfg["guardrails"]["block_requires_human_if_confidence_below"],
                   "price_per_million_tokens": ev["price_per_million_tokens"], "llm_evaluated": use_llm},
        "classifier_full_dataset": classifier_full,
        "setups": {name: _setup_summary(rs, ev) for name, rs in by_setup.items()},
        "routing": _routing_report(by_setup["hybrid"]) if "hybrid" in by_setup else None,
        "fairness": fairness_report(list(df["text"]), df["label"], full_probs),
    }
    results["safety"] = _safety(all_rows, pipes, sample, cfg_eval, client if use_llm else None)
    if use_llm:
        log = client.call_log_summary()
        lats = log.pop("api_latencies_s")
        results["llm_quality"] = {
            **log,
            "api_latency_s": latency_summary(lats),
            "new_api_calls_this_run": client.new_calls,
            "cache_hits_this_run": client.cache_hits,
            "reviewer_stats": {n: r.stats_dict() for n, r in reviewers.items()},
        }
        if consistency_k > 0:
            band = [r["id"] for r in by_setup["hybrid"] if r["used_llm"]][:consistency_n]
            texts = list(sample.set_index("id").loc[band, "text"])
            results["consistency"] = consistency_check(client, cfg_eval, texts, consistency_k)
    if run_adversarial_tests:
        results["adversarial"] = run_adversarial(cfg_eval, score_fn, out_dir)
    if run_resilience_tests:
        results["resilience"] = run_resilience(cfg_eval, out_dir)

    pd.DataFrame(all_rows).to_csv(out_dir / "per_comment.csv", index=False)
    return results