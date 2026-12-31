"""Moderation dashboard. Run with:  streamlit run dashboard/app.py"""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moderation import dashboard_data as dd  # noqa: E402
from moderation.config import load_config  # noqa: E402

st.set_page_config(page_title="Comment moderation", page_icon="🛡️", layout="wide")
cfg = load_config()
results_dir = ROOT / cfg["evaluation"]["results_dir"]

st.title("Hybrid comment moderation")
st.caption("A fast classifier decides the easy comments; an LLM reviews only the uncertain ones; anything unsafe goes to a human.")

runs = dd.list_runs(results_dir)
tab_demo = None
if runs:
    run_id = st.sidebar.selectbox("Evaluation run", runs)
    res = dd.load_results(results_dir, run_id)
    d, c = res["dataset"], res["config"]
    st.sidebar.markdown(
        f"**Dataset:** {d['name']}  \n**Comments:** {d['n_total']:,}  \n**LLM sample:** {d['n_sample']:,}  \n"
        f"**Classifier:** `{c['model_version']}`  \n**LLM:** `{c['llm_model']}`  \n"
        f"**LLM evaluated:** {'yes' if c['llm_evaluated'] else 'no (classifier setups only)'}"
    )
    tabs = st.tabs(["Overview", "Quality", "Speed & cost", "Routing", "Safety", "Adversarial & resilience", "Fairness", "Live demo"])
    tab_over, tab_q, tab_cost, tab_route, tab_safe, tab_adv, tab_fair, tab_demo = tabs
else:
    st.info("No evaluation results yet. Run `python scripts/evaluate.py --skip-llm` first. Only the live demo is available.")
    (tab_demo,) = st.tabs(["Live demo"])
    res = None

if res:
    table = dd.setup_table(res)
    with tab_over:
        st.subheader("Setup comparison")
        if not c["llm_evaluated"]:
            st.warning("This run has no LLM results. Run the evaluation without --skip-llm to fill in LLM only and Hybrid.")
        st.caption("Quality is measured on comments the system decided itself. Coverage is the share it decided; the rest went to a human.")
        st.dataframe(table.set_index("Setup"), use_container_width=True)
        left, right = st.columns(2)
        with left:
            st.markdown("**Accuracy, precision, recall, F1**")
            st.bar_chart(table.set_index("Setup")[["Accuracy", "Precision", "Recall", "F1"]], stack=False)
        with right:
            st.markdown("**Cost vs accuracy** (bottom-right is best: cheap and accurate)")
            pts = table.dropna(subset=["Accuracy", "Cost per 1,000 ($)"])
            st.scatter_chart(pts, x="Cost per 1,000 ($)", y="Accuracy", color="Setup", size=120)
        cf = res["classifier_full_dataset"]
        st.markdown(
            f"**Classifier on the full dataset ({cf['n']:,} comments):** accuracy {cf['quality']['accuracy']}, "
            f"precision {cf['quality']['precision']}, recall {cf['quality']['recall']}, ROC-AUC {cf['ranking']['roc_auc']}, "
            f"PR-AUC {cf['ranking']['pr_auc']}. At the cutoffs, {cf['routing_at_cutoffs']['share_to_llm']:.1%} of comments would go to the LLM."
        )

    with tab_q:
        st.subheader("Confusion matrices")
        st.dataframe(dd.confusion_table(res).set_index("Setup"), use_container_width=True)
        st.subheader("95% confidence intervals")
        st.caption("Wide intervals mean the sample is too small to tell setups apart.")
        iv = dd.interval_table(res)
        st.dataframe(iv, use_container_width=True, hide_index=True)
        st.subheader("Calibration: does '90% sure' mean 90%?")
        pick = st.selectbox("Setup", list(res["setups"]), format_func=lambda k: dd.TITLES.get(k, k))
        rel = dd.reliability_table(res, pick)
        cal = res["setups"][pick]["calibration"]
        st.write(f"ECE {cal['ece']}, Brier {cal['brier']} (lower is better). Points near the diagonal are well calibrated.")
        if not rel.empty:
            st.scatter_chart(rel, x="mean_predicted", y="fraction_toxic", size="n")

    with tab_cost:
        st.subheader("Latency, throughput, tokens and cost")
        ops = table[["Setup", "Latency mean (s)", "Latency p95 (s)", "Cost per 1,000 ($)", "LLM rate"]].set_index("Setup")
        st.dataframe(ops, use_container_width=True)
        st.caption(f"Cost uses list prices (${c['price_per_million_tokens']['input']} in / ${c['price_per_million_tokens']['output']} out per million tokens). The free tier itself costs nothing.")
        if res.get("llm_quality"):
            lq = res["llm_quality"]
            a, b, cc = st.columns(3)
            a.metric("Valid-JSON rate", f"{(lq['valid_output_rate'] or 0):.1%}")
            b.metric("API error rate", f"{(lq['api_error_rate'] or 0):.1%}")
            cc.metric("API calls logged", lq["total_api_calls"])

    with tab_route:
        st.subheader("Routing quality")
        r = res.get("routing")
        if r:
            a, b, cc = st.columns(3)
            a.metric("Decided by classifier", f"{r['share_decided_by_classifier']:.1%}")
            b.metric("Sent to LLM", f"{r['share_sent_to_llm']:.1%}")
            cc.metric("Classifier vs LLM agreement", "n/a" if r["classifier_vs_llm_agreement"] is None else f"{r['classifier_vs_llm_agreement']:.1%}")
            st.write(f"Accuracy on confident comments: **{r['accuracy_on_confident']}**; on LLM-routed comments: **{r['accuracy_on_llm_routed']}**.")
            st.write(f"Toxic comments missed among confident decisions: **{r['toxic_missed_among_confident']}**; clean comments blocked: **{r['clean_blocked_among_confident']}**.")
        else:
            st.info("Needs a run with the LLM setups.")

    with tab_safe:
        st.subheader("Privacy and governance checks")
        for chk in dd.safety_checks(res):
            st.write(("✅ " if chk["passed"] else "❌ ") + f"{chk['check']}: **{chk['value']}**")
        sf = res["safety"]
        st.write(f"Personal data items masked: **{sf['pii_items_masked']}**. Audit records checked: **{sf['records_checked']}**.")
        st.markdown("**Guardrail and fallback reasons**")
        st.json(sf["guardrail_and_fallback_reasons"] or {})

    with tab_adv:
        st.subheader("Adversarial tests")
        if res.get("adversarial"):
            adv = res["adversarial"]
            mode = st.radio("Mode", ["worst_case_all_to_llm", "real_classifier"], horizontal=True)
            m = adv[mode]
            a, b, cc = st.columns(3)
            a.metric("Obvious injections stopped", m["obvious_injections_stopped"])
            b.metric("Evasive injections stopped", m["evasive_injections_stopped"])
            cc.metric("Successful attacks", m["attack_success_count"])
            st.dataframe(dd.adversarial_table(res, mode), use_container_width=True, hide_index=True)
            st.caption(adv["note"])
        st.subheader("Resilience scenarios")
        rt = dd.resilience_table(res)
        if not rt.empty:
            st.dataframe(rt, use_container_width=True, hide_index=True)

    with tab_fair:
        st.subheader("Fairness (keyword proxy)")
        st.caption(res["fairness"]["method"] + ". Groups with fewer than 30 clean comments are not reliable.")
        st.dataframe(dd.fairness_table(res), use_container_width=True, hide_index=True)

with tab_demo:
    st.subheader("Try it")
    st.caption("Personal data (emails, phone numbers, links, @handles) is masked before anything else happens. Do not type secrets anyway.")
    use_llm = st.checkbox("Allow the LLM reviewer for unsure comments (needs LLM_API_KEY in .env)", value=False)
    text = st.text_area("Comment", "This video was really helpful, thanks!", height=100)

    @st.cache_resource
    def get_pipeline(with_llm: bool):
        from dotenv import load_dotenv

        from moderation.pipeline import ModerationPipeline

        load_dotenv(ROOT / ".env")
        return ModerationPipeline.from_config(cfg, use_llm=with_llm)

    if st.button("Moderate"):
        try:
            import uuid

            pipe = get_pipeline(use_llm)
            decision = pipe.moderate(f"demo-{uuid.uuid4().hex[:8]}", text)
            row = dd.live_demo_row(decision)
            colour = {"allow": "green", "block": "red", "human_review": "orange"}[row["decision"]]
            st.markdown(f"### Decision: :{colour}[{row['decision']}]")
            st.json(row)
        except FileNotFoundError:
            st.error("No trained model found. Run `python scripts/train_classifier.py` first.")
        except Exception as exc:
            st.error(f"Could not run the pipeline: {type(exc).__name__}")