"""Train the fast classifier and evaluate it on the VALIDATION set.

Run from the project root:  python scripts/train_classifier.py

The locked test set is NOT used here. It is touched once, at the very end (Phase 8).
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moderation.classifier import predict_proba_toxic, save_model, train  # noqa: E402
from moderation.config import load_config  # noqa: E402
from moderation.metrics import classification_metrics, routing_report  # noqa: E402

DATA = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"


def main():
    cfg = load_config()
    train_df = pd.read_csv(DATA / "train.csv").dropna(subset=["text"])
    val_df = pd.read_csv(DATA / "val.csv").dropna(subset=["text"])
    print(f"Training on {len(train_df):,} comments, validating on {len(val_df):,}...")

    model = train(train_df)
    probs = predict_proba_toxic(model, val_df["text"])

    quality = classification_metrics(val_df["label"], probs, threshold=0.5)
    low, high = cfg["routing"]["low_cutoff"], cfg["routing"]["high_cutoff"]
    routing = routing_report(val_df["label"], probs, low, high)
    sweep = [
        routing_report(val_df["label"], probs, lo, hi)
        for lo, hi in [(0.05, 0.95), (0.10, 0.90), (0.05, 0.80), (0.10, 0.70), (0.20, 0.80)]
    ]

    print("\n== Quality on validation set (threshold 0.5) ==")
    print(json.dumps(quality, indent=2))
    print(f"\n== Routing at configured cutoffs ({low} / {high}) ==")
    print(json.dumps(routing, indent=2))
    print("\n== Cutoff sweep: share sent to LLM vs accuracy on the rest ==")
    for r in sweep:
        acc = r["accuracy_on_confident"]
        print(
            f"low={r['low']:.2f} high={r['high']:.2f}  "
            f"to_LLM={r['share_sent_to_llm']:.1%}  "
            f"accuracy_on_confident={acc if acc is None else format(acc, '.4f')}  "
            f"toxic_missed={r['toxic_missed_among_confident']}  "
            f"false_blocks={r['false_blocks_among_confident']}"
        )

    meta = save_model(
        model,
        MODEL_DIR,
        extra_meta={"train_rows": len(train_df), "val_pr_auc": quality["pr_auc"], "val_f1": quality["f1"]},
    )
    print(f"\nSaved model version {meta['model_version']} to {MODEL_DIR}")

    # Optional experiment tracking: skipped quietly if MLflow is not installed.
    try:
        import mlflow

        # Newer MLflow versions no longer accept the plain-folder backend, so use SQLite.
        mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
        mlflow.set_experiment("fast-classifier")
        with mlflow.start_run(run_name=meta["model_version"]):
            mlflow.log_params({"low_cutoff": low, "high_cutoff": high, "train_rows": len(train_df)})
            mlflow.log_metrics({k: v for k, v in quality.items() if isinstance(v, float)})
            mlflow.log_metrics(
                {
                    "share_sent_to_llm": routing["share_sent_to_llm"],
                    "accuracy_on_confident": routing["accuracy_on_confident"] or 0.0,
                }
            )
        print("Logged run to MLflow (view with: mlflow ui)")
    except ImportError:
        print("MLflow not installed, skipping tracking (pip install mlflow to enable).")
    except Exception as exc:  # tracking must never break training; the model is already saved
        print(f"MLflow tracking failed ({type(exc).__name__}: {exc}). Model was saved anyway.")


if __name__ == "__main__":
    main()