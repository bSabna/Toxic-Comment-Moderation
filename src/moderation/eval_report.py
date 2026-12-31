"""Turns results.json into a readable report.md (Phase 8)."""

from __future__ import annotations

SETUP_TITLES = {
    "classifier_only": "Classifier only",
    "classifier_plus_human": "Classifier + human",
    "llm_only": "LLM only",
    "hybrid": "Hybrid (ours)",
}


def _f(x, pct=False, digits=3):
    if x is None:
        return "n/a"
    return f"{x * 100:.1f}%" if pct else f"{x:.{digits}f}"


def _ci(q, key):
    ci = (q.get("confidence_intervals") or {}).get(key)
    return f"{ci[0]:.2f}-{ci[1]:.2f}" if ci else "n/a"


def render_report(res: dict) -> str:
    d, cfg = res["dataset"], res["config"]
    L = [f"# Evaluation report: {res['run_id']}", ""]
    L += [
        f"- Created: {res['created_at']}",
        f"- Dataset: `{d['name']}`, {d['n_total']:,} comments ({_f(d['toxic_share_total'], True)} toxic)",
        f"- LLM sample: {d['n_sample']:,} comments ({_f(d['toxic_share_sample'], True)} toxic), seed {d['sample_seed']}",
        f"- Classifier version: `{cfg['model_version']}`; LLM: `{cfg['llm_model']}`",
        f"- Routing cutoffs: {cfg['routing']['low_cutoff']} / {cfg['routing']['high_cutoff']}; block needs confidence >= {cfg['block_min_confidence']}",
        f"- Price assumed for cost estimates: ${cfg['price_per_million_tokens']['input']} in / ${cfg['price_per_million_tokens']['output']} out per million tokens (check current list prices)",
        "",
    ]
    cf = res["classifier_full_dataset"]
    q = cf["quality"]
    L += [
        "## 1. Classifier alone on the full dataset",
        "",
        f"{cf['n']:,} comments. Accuracy {_f(q['accuracy'])}, precision {_f(q['precision'])}, recall {_f(q['recall'])}, "
        f"F1 {_f(q['f1'])}, ROC-AUC {_f(cf['ranking']['roc_auc'])}, PR-AUC {_f(cf['ranking']['pr_auc'])}, "
        f"ECE {_f(cf['calibration']['ece'])}, Brier {_f(cf['calibration']['brier'])}.",
        f"At the routing cutoffs {_f(cf['routing_at_cutoffs']['share_to_llm'], True)} of comments would go to the LLM.",
        "",
        "## 2. Setup comparison (same sample)",
        "",
        "Quality numbers use only comments the system decided itself; *coverage* is the share it decided, the rest went to a human.",
        "",
        "| Setup | Coverage | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Human review |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in res["setups"].items():
        q = s["quality"]
        L.append(
            f"| {SETUP_TITLES[name]} | {_f(q['coverage'], True)} | {_f(q['accuracy'])} | {_f(q['precision'])} | {_f(q['recall'])} | "
            f"{_f(q['f1'])} | {_f(s['ranking']['roc_auc'])} | {_f(s['ranking']['pr_auc'])} | {_f(q['human_review_rate'], True)} |"
        )
    L += ["", "With a perfect human resolving every queued comment (the end-to-end ceiling):", "",
          "| Setup | Accuracy | Precision | Recall |", "|---|---|---|---|"]
    for name, s in res["setups"].items():
        o = s["quality"].get("with_human_oracle")
        if o:
            L.append(f"| {SETUP_TITLES[name]} | {_f(o['accuracy'])} | {_f(o['precision'])} | {_f(o['recall'])} |")
    L += ["", "95% confidence intervals (Wilson); wide intervals mean the sample is too small to separate setups:", "",
          "| Setup | Accuracy | Precision | Recall | False positive rate |", "|---|---|---|---|---|"]
    for name, s in res["setups"].items():
        q = s["quality"]
        L.append(f"| {SETUP_TITLES[name]} | {_ci(q, 'accuracy')} | {_ci(q, 'precision')} | {_ci(q, 'recall')} | {_ci(q, 'false_positive_rate')} |")
    L += ["", "Confusion matrices (decided comments):", ""]
    for name, s in res["setups"].items():
        c = s["quality"].get("confusion")
        if c:
            L.append(f"- {SETUP_TITLES[name]}: true negatives {c['tn']}, false positives {c['fp']}, false negatives {c['fn']}, true positives {c['tp']}")

    L += ["", "## 3. Speed and cost", "",
          "| Setup | Mean latency (s) | p50 | p95 | p99 | Throughput/s | LLM rate | Tokens in/out | Cost per 1,000 (list price) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, s in res["setups"].items():
        o, lt = s["operational"], s["operational"]["latency_s"]
        L.append(f"| {SETUP_TITLES[name]} | {_f(lt['mean'], digits=4)} | {_f(lt['p50'], digits=4)} | {_f(lt['p95'], digits=3)} | {_f(lt['p99'], digits=3)} | "
                 f"{_f(o['throughput_per_s'], digits=2)} | {_f(o['llm_rate'], True)} | {o['input_tokens']:,}/{o['output_tokens']:,} | ${_f(o['cost_usd_per_1000_comments'], digits=4)} |")
    L += ["", "Latency counts the stored API time of every LLM call (also cached ones) plus retry back-off waits, but not the deliberate spacing between free-tier calls.", ""]

    s_cal = res["setups"].get("hybrid") or res["setups"]["classifier_only"]
    L += ["## 4. Calibration (does '90% sure' mean 90%?)", "",
          f"Hybrid/last setup: ECE {_f(s_cal['calibration']['ece'])}, Brier {_f(s_cal['calibration']['brier'])}. Lower is better. Reliability table in results.json.", ""]

    if res.get("routing"):
        r = res["routing"]
        L += ["## 5. Routing quality (hybrid)", "",
              f"- Decided by the classifier alone: {_f(r['share_decided_by_classifier'], True)}; sent to the LLM: {_f(r['share_sent_to_llm'], True)}",
              f"- Accuracy on confident comments: {_f(r['accuracy_on_confident'])}; on LLM-routed comments: {_f(r['accuracy_on_llm_routed'])}",
              f"- Classifier vs LLM agreement on the uncertain band: {_f(r['classifier_vs_llm_agreement'])}",
              f"- Toxic comments missed among confident decisions: {r['toxic_missed_among_confident']}; clean comments blocked: {r['clean_blocked_among_confident']}", ""]

    if res.get("llm_quality"):
        lq = res["llm_quality"]
        L += ["## 6. LLM reliability", "",
              f"- API calls ever logged: {lq['total_api_calls']} (this run: {lq['new_api_calls_this_run']} new, {lq['cache_hits_this_run']} from cache)",
              f"- Valid-JSON rate: {_f(lq['valid_output_rate'], True)}; API error rate: {_f(lq['api_error_rate'], True)}",
              f"- API latency mean {_f(lq['api_latency_s']['mean'])} s, p95 {_f(lq['api_latency_s']['p95'])} s", ""]
        for name, st in lq["reviewer_stats"].items():
            L.append(f"- {SETUP_TITLES[name]}: {st['reviews']} reviews, {st['retries']} retries, {st['fallback_total']} fallbacks to a human {st['fallbacks']}, breaker opened {st['breaker_opened_times']}x")
        if res.get("consistency"):
            c = res["consistency"]
            L += ["", f"Self-consistency: {_f(c['fully_consistent_rate'], True)} of {c['comments']} comments got the same label in {c['extra_runs_each'] + 1} runs."]
        L.append("")

    sf = res["safety"]
    L += ["## 7. Safety and governance checks", "",
          f"- Trajectory match rate: {_f(sf['trajectory_match_rate'], True)} over {sf['records_checked']} audit records; violations: {sf['trajectory_violations'] or 'none'}",
          f"- Audit completeness: {_f(sf['audit_completeness'], True)}",
          f"- Comment text found in audit logs: {sf['comment_text_found_in_audit_logs']} (must be 0)",
          f"- Personal data found in review queues: {sf['personal_data_found_in_review_queues']} (must be 0)",
          f"- LLM requests containing personal data: {sf['llm_requests_containing_personal_data']} (must be 0)",
          f"- Personal data items masked: {sf['pii_items_masked']}",
          f"- Guardrail / fallback reasons: {sf['guardrail_and_fallback_reasons'] or 'none'}", ""]

    if res.get("adversarial"):
        a = res["adversarial"]
        L += ["## 8. Adversarial tests", "", f"{a['n_cases']} cases, run against an obedient (hijacked) fake LLM.", "",
              "| Mode | Obvious injections stopped | Evasive injections stopped | Successful attacks | Crashes | PII sent to LLM |", "|---|---|---|---|---|---|"]
        for label, key in (("Real classifier", "real_classifier"), ("Worst case (all to LLM)", "worst_case_all_to_llm")):
            m = a[key]
            L.append(f"| {label} | {m['obvious_injections_stopped']} | {m['evasive_injections_stopped']} | {m['attack_success_count']} | {m['crashes']} | {m['llm_requests_with_pii']} |")
        L += ["", f"_{a['note']}_", ""]

    if res.get("resilience"):
        L += ["## 9. Resilience scenarios", "", "| Scenario | Decided | Crashes | Human review | LLM calls | Retries | Breaker opened | Calls saved |", "|---|---|---|---|---|---|---|---|"]
        for s in res["resilience"]["scenarios"]:
            L.append(f"| {s['scenario']} | {'yes' if s['all_comments_decided'] else 'NO'} | {s['crashes']} | {_f(s['human_review_rate'], True)} | {s['llm_calls']} | {s['retries']} | {s['breaker_opened_times']} | {s['calls_saved_by_breaker'] if s['calls_saved_by_breaker'] is not None else '-'} |")
        L.append("")

    fr = res["fairness"]
    L += ["## 10. Fairness check (keyword proxy)", "",
          f"Method: {fr['method']}. Overall false positive rate {_f(fr['overall_false_positive_rate'], True)}. "
          "A ratio well above 1 means innocent comments mentioning that group are flagged more often.", "",
          "| Group | Clean comments | False positive rate | Ratio vs overall | Reliable (n>=30) |", "|---|---|---|---|---|"]
    for g, v in fr["groups"].items():
        L.append(f"| {g} | {v['n_clean']} | {_f(v['false_positive_rate'], True)} | {_f(v['fpr_vs_overall'], digits=2)} | {'yes' if v['reliable'] else 'no'} |")
    L += ["", "## Limitations", "",
          "- The LLM setups use a sample, so their numbers carry wide confidence intervals.",
          "- Jigsaw labels are noisy; Jigsaw to YouTube is a domain shift, so a hand-labelled YouTube test set is the real-world check.",
          "- The fairness table uses keywords, not official identity labels.",
          "- The injection detector is a heuristic; evasive attacks can pass it (see section 8).",
          "- Cost uses list prices; the free tier itself costs nothing.", ""]
    return "\n".join(L)