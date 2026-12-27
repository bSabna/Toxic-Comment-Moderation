import numpy as np
import pandas as pd
import pytest

from moderation.classifier import load_model, predict_proba_toxic, save_model, train
from moderation.metrics import classification_metrics, routing_report

NICE = ["great video thanks", "love this so much", "very helpful tutorial", "nice work well done", "good explanation"]
MEAN = ["you are an idiot", "shut up stupid fool", "what a moron loser", "idiot trash garbage", "stupid pathetic loser"]


def synthetic(n_each=300):
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(n_each):
        rows.append({"text": f"{rng.choice(NICE)} {rng.integers(1000)}", "label": 0})
        rows.append({"text": f"{rng.choice(MEAN)} {rng.integers(1000)}", "label": 1})
    return pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)


def test_model_separates_classes():
    df = synthetic()
    model = train(df)
    probs = predict_proba_toxic(model, ["you stupid idiot", "thanks great video"])
    assert probs[0] > 0.8
    assert probs[1] < 0.2


def test_probabilities_are_valid():
    model = train(synthetic())
    probs = predict_proba_toxic(model, ["anything at all", ""])
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_training_needs_both_classes():
    df = synthetic()
    with pytest.raises(ValueError):
        train(df[df["label"] == 0])


def test_training_needs_right_columns():
    with pytest.raises(ValueError):
        train(pd.DataFrame({"foo": [1]}))


def test_save_and_load_roundtrip(tmp_path):
    model = train(synthetic())
    meta = save_model(model, tmp_path, extra_meta={"note": "test"})
    loaded, loaded_meta = load_model(tmp_path)
    assert loaded_meta["model_version"] == meta["model_version"]
    assert predict_proba_toxic(loaded, ["you idiot"]) == predict_proba_toxic(model, ["you idiot"])


def test_load_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path)


def test_metrics_perfect_and_worst_cases():
    y = [0, 0, 1, 1]
    perfect = classification_metrics(y, [0.1, 0.2, 0.8, 0.9])
    assert perfect["accuracy"] == 1.0 and perfect["f1"] == 1.0 and perfect["roc_auc"] == 1.0
    assert perfect["confusion"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    worst = classification_metrics(y, [0.9, 0.8, 0.2, 0.1])
    assert worst["accuracy"] == 0.0
    assert worst["false_positive_rate"] == 1.0 and worst["false_negative_rate"] == 1.0


def test_routing_report_counts():
    y = [0, 0, 1, 1, 1]
    p = [0.05, 0.5, 0.95, 0.5, 0.3]
    r = routing_report(y, p, low=0.1, high=0.9)
    assert r["n_sent_to_llm"] == 3  # 0.5, 0.5, 0.3
    assert r["share_decided_by_classifier"] == pytest.approx(0.4)
    assert r["accuracy_on_confident"] == 1.0
    assert r["toxic_missed_among_confident"] == 0


def test_routing_report_flags_confident_mistakes():
    y = [1, 0]
    p = [0.02, 0.97]  # confidently wrong both ways
    r = routing_report(y, p, low=0.1, high=0.9)
    assert r["accuracy_on_confident"] == 0.0
    assert r["toxic_missed_among_confident"] == 1
    assert r["false_blocks_among_confident"] == 1