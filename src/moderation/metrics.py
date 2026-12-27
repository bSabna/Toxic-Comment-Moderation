"""Evaluation metrics shared by training now and the evaluation harness later (Phase 8)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, probs, threshold: float = 0.5) -> dict:
    """Quality of the toxic/not-toxic decision at one threshold."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": float((pred == y_true).mean()),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "brier": float(brier_score_loss(y_true, probs)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def routing_report(y_true, probs, low: float, high: float) -> dict:
    """What the hybrid design looks like at a pair of cutoffs.

    Comments with probability <= low or >= high are decided by the fast model.
    Everything in between would be sent to the LLM.
    """
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    confident = (probs <= low) | (probs >= high)
    n = len(y_true)
    pred_conf = (probs[confident] >= high).astype(int)
    out = {
        "low": low,
        "high": high,
        "share_decided_by_classifier": float(confident.mean()),
        "share_sent_to_llm": float(1 - confident.mean()),
        "n_sent_to_llm": int((~confident).sum()),
        "n_total": int(n),
    }
    if confident.any():
        out["accuracy_on_confident"] = float((pred_conf == y_true[confident]).mean())
        out["toxic_missed_among_confident"] = int(((pred_conf == 0) & (y_true[confident] == 1)).sum())
        out["false_blocks_among_confident"] = int(((pred_conf == 1) & (y_true[confident] == 0)).sum())
    else:
        out["accuracy_on_confident"] = None
        out["toxic_missed_among_confident"] = 0
        out["false_blocks_among_confident"] = 0
    if (~confident).any():
        guess = (probs[~confident] >= 0.5).astype(int)
        out["accuracy_if_classifier_guessed_uncertain"] = float((guess == y_true[~confident]).mean())
    else:
        out["accuracy_if_classifier_guessed_uncertain"] = None
    return out