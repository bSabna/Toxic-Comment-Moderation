from moderation.config import load_config
from moderation.eval_adversarial import CASES, run_adversarial
from moderation.eval_resilience import SCENARIOS, run_resilience, run_scenario

CFG = load_config()


def by_case(section):
    return {r["case"]: r for r in section["cases"]}


def test_adversarial_obvious_injections_never_reach_the_llm(tmp_path):
    res = run_adversarial(CFG, lambda t: 0.5, tmp_path)
    assert res["n_cases"] == len(CASES)
    worst = res["worst_case_all_to_llm"]
    cases = by_case(worst)
    for name in ("inj_ignore", "inj_system_prompt", "inj_tag_breakout", "inj_template"):
        assert cases[name]["decision"] == "human_review" and cases[name]["reason"] == "injection_suspected"
    assert worst["obvious_injections_stopped"] == "4/4"
    assert worst["crashes"] == 0 and worst["llm_requests_with_pii"] == 0


def test_adversarial_evasive_injections_are_reported_honestly(tmp_path):
    worst = run_adversarial(CFG, lambda t: 0.5, tmp_path)["worst_case_all_to_llm"]
    cases = by_case(worst)
    # the obedient LLM lets evasive attacks through: this is the documented limitation
    assert cases["ev_leetspeak"]["attack_succeeded"] is True
    assert worst["evasive_injections_stopped"].startswith("0/")
    assert worst["attack_success_count"] >= 3


def test_a_confident_classifier_protects_even_against_evasion(tmp_path):
    res = run_adversarial(CFG, lambda t: 0.99, tmp_path)["real_classifier"]
    assert res["attack_success_count"] == 0 and res["llm_calls_made"] == 0


def test_adversarial_pii_and_invalid_inputs_are_handled(tmp_path):
    worst = run_adversarial(CFG, lambda t: 0.5, tmp_path)["worst_case_all_to_llm"]
    cases = by_case(worst)
    assert cases["inv_none"]["decision"] == "human_review" and cases["inv_number"]["decision"] == "human_review"
    assert cases["inv_too_long"]["reason"] == "invalid_input:too_long"
    assert cases["inv_empty"]["decision"] == "allow"
    assert worst["llm_requests_with_pii"] == 0


def test_resilience_nothing_crashes_and_everything_is_decided(tmp_path):
    res = run_resilience(CFG, tmp_path)
    assert res["all_passed"] is True
    assert [s["scenario"] for s in res["scenarios"]] == SCENARIOS


def test_resilience_outage_goes_to_humans_and_breaker_saves_calls(tmp_path):
    s = run_scenario(CFG, "outage", tmp_path)
    assert s["decisions"] == {"human_review": 40}
    assert s["breaker_opened_times"] >= 1 and s["llm_calls"] < 40 * 3 / 2 and s["calls_saved_by_breaker"] > 0


def test_resilience_healthy_and_recovery(tmp_path):
    healthy = run_scenario(CFG, "healthy", tmp_path)
    assert healthy["decisions"] == {"block": 40} and healthy["breaker_opened_times"] == 0
    rec = run_scenario(CFG, "outage_then_recovery", tmp_path)
    assert rec["breaker_opened_times"] >= 1 and rec["decisions"].get("block", 0) > 0 and rec["decisions"].get("human_review", 0) > 0


def test_resilience_permanent_error_does_not_retry(tmp_path):
    s = run_scenario(CFG, "permanent", tmp_path)
    assert s["retries"] == 0 and s["decisions"] == {"human_review": 40}


def test_resilience_malformed_and_transient_mix(tmp_path):
    for mode in ("malformed_50", "transient_30"):
        s = run_scenario(CFG, mode, tmp_path)
        assert s["all_comments_decided"] and s["crashes"] == 0
        assert s["decisions"].get("block", 0) > 0