"""Phase 4: the fast classifier (TF-IDF + logistic regression).

It returns the probability that a comment is toxic. The router (Phase 6) uses
that probability: very low or very high -> decide now, in between -> ask the LLM.

Design choice: no class re-weighting by default. Re-weighting makes the model
catch more toxic comments but distorts its probabilities, and the routing
cutoffs depend on probabilities that mean what they say.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MODEL_FILE = "classifier.joblib"
META_FILE = "classifier_meta.json"


def build_pipeline(C: float = 4.0, max_features: int = 100_000, class_weight=None) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=max_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            ("clf", LogisticRegression(C=C, max_iter=1000, class_weight=class_weight)),
        ]
    )


def train(train_df: pd.DataFrame, **kwargs) -> Pipeline:
    if not {"text", "label"} <= set(train_df.columns):
        raise ValueError("train_df needs 'text' and 'label' columns")
    if train_df["label"].nunique() < 2:
        raise ValueError("Training data must contain both classes")
    model = build_pipeline(**kwargs)
    model.fit(train_df["text"].fillna(""), train_df["label"])
    return model


def predict_proba_toxic(model: Pipeline, texts) -> list[float]:
    """Probability of 'toxic' for each text."""
    return model.predict_proba(list(texts))[:, 1].tolist()


def save_model(model: Pipeline, model_dir: str | Path, extra_meta: dict | None = None) -> dict:
    """Save the model with a version stamp so every decision can name its model."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / MODEL_FILE)
    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    meta = {"model_version": version, "type": "tfidf+logreg", **(extra_meta or {})}
    with open(model_dir / META_FILE, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def load_model(model_dir: str | Path):
    model_dir = Path(model_dir)
    path = model_dir / MODEL_FILE
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run scripts/train_classifier.py first.")
    with open(model_dir / META_FILE, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    return joblib.load(path), meta