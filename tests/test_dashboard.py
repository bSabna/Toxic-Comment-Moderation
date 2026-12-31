import json
from pathlib import Path

import pandas as pd
import pytest

from moderation import dashboard_data as dd
from moderation.config import load_config
from moderation.eval_cache import CachingLLMClient
from moderation.eval_runner import run_evaluation
from moderation.fake_llm import FakeLLM, verdict_json
from moderation.pipeline import Decision

CFG = load_config()
ROOT = Path(__file__).resolve().parents[1]


def score(t):
    return 0.97 if "idiot" in t else (0.5 if "hmm" in t else 0.02)


@pytest.fixture(scope="module")
def results_dir(tmp_path_factory):
    base = tmp_path_factory.mktemp("res")
    rows = [{"id": f"i{k}", "text": ("you idiot" if k % 5 == 0 else "hmm odd" if k % 7 == 0 else "nice") + f" {k}", "label": int(k % 5 == 0)} for k in range(150)]
    client = CachingLLMClient(FakeLLM(default=verdict_json("not_toxic", 0.9)), base / "cache", "m")
    out = base / "20261231-000000_test"
    res = run_evaluation(CFG, pd.DataFrame(rows), score, lambda ts: [score(t) for t in ts], client, out, sample_size=80)
    (out / "results.json").write_text(json.dumps(res), encoding="utf-8")
    (base / "20260101-000000_older").mkdir()  # unfinished folder: no results.json
    return base


def test_list_runs_only_finished_newest_first(results_dir):
    assert dd.list_runs(results_dir) == ["20261231-000000_test"]
    assert dd.list_runs(results_dir / "missing") == []


def test_tables_have_expected_shape(results_dir):
    res = dd.load_results(results_dir, "20261231-000000_test")
    t = dd.setup_table(res)
    assert list(t["Setup"]) == ["Classifier only", "Classifier + human", "LLM only", "Hybrid (ours)"]
    assert {"Accuracy", "Cost per 1,000 ($)", "Coverage"} <= set(t.columns)
    assert not dd.confusion_table(res).empty and not dd.interval_table(res).empty
    assert {"mean_predicted", "fraction_toxic"} <= set(dd.reliability_table(res, "hybrid").columns)
    assert len(dd.fairness_table(res)) == 12
    assert len(dd.adversarial_table(res)) > 0 and len(dd.resilience_table(res)) == 6


def test_safety_checks_pass_on_a_clean_run(results_dir):
    res = dd.load_results(results_dir, "20261231-000000_test")
    checks = dd.safety_checks(res)
    assert len(checks) == 5 and all(c["passed"] for c in checks)
    res["safety"]["comment_text_found_in_audit_logs"] = 2
    assert not all(c["passed"] for c in dd.safety_checks(res))


def test_live_demo_row_never_contains_the_original_text():
    d = Decision("c1", "allow", "not_toxic", "classifier", ["validate", "mask"], classifier_prob=0.01234567,
                 masked_text="mail me at [EMAIL]", pii_masked={"EMAIL": 1})
    row = dd.live_demo_row(d)
    assert row["classifier_prob"] == 0.0123 and row["text_the_system_saw"] == "mail me at [EMAIL]"
    assert "@" not in json.dumps(row)


def test_app_starts_without_results_and_with_results(results_dir, tmp_path, monkeypatch):
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    app = str(ROOT / "dashboard" / "app.py")
    at = streamlit_testing.AppTest.from_file(app, default_timeout=60).run()
    assert not at.exception  # works whether or not results exist in the project
    import moderation.dashboard_data as mod

    monkeypatch.setattr(mod, "list_runs", lambda d: ["20261231-000000_test"])
    monkeypatch.setattr(mod, "load_results", lambda d, r: dd_load(results_dir))
    at2 = streamlit_testing.AppTest.from_file(app, default_timeout=60).run()
    assert not at2.exception
    assert len(at2.tabs) == 8 and len(at2.dataframe) >= 5


def dd_load(results_dir):
    return json.loads((results_dir / "20261231-000000_test" / "results.json").read_text(encoding="utf-8"))