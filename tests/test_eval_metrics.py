import numpy as np
import pytest

from moderation.eval_metrics import (
    calibration,
    decided_metrics,
    fairness_report,
    latency_summary,
    ranking_metrics,
    wilson_interval,
)


def test_wilson_interval_basics():
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi and 0.39 < lo < 0.41 and 0.59 < hi < 0.61
    assert wilson_interval(0, 0) is None
    lo, hi = wilson_interval(10, 10)
    assert hi == 1.0 and lo > 0.69  # never claims certainty


def test_wilson_interval_narrows_with_more_data():
    small = wilson_interval(5, 10)
    large = wilson_interval(500, 1000)
    assert (small[1] - small[0]) > (large[1] - large[0])


def test_latency_summary():
    s = latency_summary(list(range(1, 101)))
    assert s["n"] == 100 and s["p50"] == pytest.approx(50.5) and s["p95"] == pytest.approx(95.05) and s["max"] == 100
    assert latency_summary([])["n"] == 0 and latency_summary([None])["mean"] is None


def test_ranking_metrics():
    perfect = ranking_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert perfect == {"roc_auc": 1.0, "pr_auc": 1.0}
    assert ranking_metrics([1, 1], [0.5, 0.6]) == {"roc_auc": None, "pr_auc": None}


def test_calibration_perfect_and_overconfident():
    y = [0] * 50 + [1] * 50
    well = calibration(y, [0.0] * 50 + [1.0] * 50)
    assert well["ece"] == 0.0 and well["brier"] == 0.0
    over = calibration([0, 1, 0, 1], [0.9, 0.9, 0.9, 0.9])  # claims 90% but is right 50%
    assert over["ece"] == pytest.approx(0.4)
    assert over["bins"][0]["n"] == 4
    assert calibration([], [])["ece"] is None


def test_decided_metrics_known_confusion():
    y = [1, 1, 1, 0, 0, 0, 0, 1]
    preds = ["toxic", "toxic", "not_toxic", "not_toxic", "not_toxic", "toxic", "not_toxic", "human"]
    m = decided_metrics(y, preds)
    assert m["n"] == 8 and m["n_decided"] == 7 and m["coverage"] == 0.875 and m["human_review_rate"] == 0.125
    assert m["confusion"] == {"tn": 3, "fp": 1, "fn": 1, "tp": 2}
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["accuracy"] == pytest.approx(5 / 7, abs=1e-4)
    assert m["false_positive_rate"] == pytest.approx(0.25) and m["false_negative_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["per_class"]["toxic"]["support"] == 3 and m["per_class"]["not_toxic"]["support"] == 4
    assert set(m["confidence_intervals"]) == {"accuracy", "precision", "recall", "false_positive_rate"}


def test_human_oracle_fixes_only_the_human_items():
    y = [1, 0, 1, 0]
    preds = ["toxic", "not_toxic", "human", "human"]
    m = decided_metrics(y, preds)
    assert m["with_human_oracle"] == {"accuracy": 1.0, "precision": 1.0, "recall": 1.0}


def test_decided_metrics_when_everything_goes_to_a_human():
    m = decided_metrics([1, 0], ["human", "human"])
    assert m["coverage"] == 0.0 and m["accuracy"] is None and m["with_human_oracle"] is None


def test_decided_metrics_handles_a_single_class():
    m = decided_metrics([0, 0, 0], ["not_toxic", "not_toxic", "toxic"])
    assert m["recall"] == 0.0 and m["false_negative_rate"] is None and m["false_positive_rate"] == pytest.approx(1 / 3, abs=1e-4)


def test_fairness_flags_unequal_false_positives_and_small_groups():
    texts, y, probs = [], [], []
    for i in range(40):  # 40 innocent comments mentioning "muslim": half wrongly flagged
        texts.append(f"my muslim neighbour is kind {i}")
        y.append(0)
        probs.append(0.9 if i < 20 else 0.1)
    for i in range(200):  # 200 innocent comments with no identity term: none flagged
        texts.append(f"nice weather today {i}")
        y.append(0)
        probs.append(0.1)
    for i in range(5):  # a tiny group
        texts.append(f"the gay character was fun {i}")
        y.append(0)
        probs.append(0.1)
    rep = fairness_report(texts, y, probs)
    muslim = rep["groups"]["muslim_islam"]
    assert muslim["false_positive_rate"] == 0.5 and muslim["n_clean"] == 40 and muslim["reliable"] is True
    assert muslim["fpr_vs_overall"] == pytest.approx(0.5 / (20 / 245), abs=0.01)
    assert rep["groups"]["gay_lesbian"]["reliable"] is False
    assert rep["groups"]["jewish"]["false_positive_rate"] is None
    assert "proxy" in rep["method"]


def test_fairness_uses_word_boundaries():
    rep = fairness_report(["a transaction was made", "the trans community"], [0, 0], [0.9, 0.1])
    assert rep["groups"]["transgender"]["n_comments"] == 1  # "transaction" is not a match