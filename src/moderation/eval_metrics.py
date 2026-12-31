"""Pure metric functions for the evaluation harness (Phase 8). No I/O, no LLM calls.

Terms (for beginners):
  * precision  - when the system says "toxic", how often is it right?
  * recall     - of all truly toxic comments, how many did it catch?
  * F1         - one number combining precision and recall
  * ROC-AUC / PR-AUC - how well the SCORES rank toxic above clean (PR-AUC matters most
                 when toxic comments are rare)
  * calibration - when it says "90% sure", is it right about 90% of the time?
  * Wilson interval - the range the true value probably lies in; wide on small samples
"""

from __future__ import annotations

import math
import re

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

TOXIC, CLEAN, HUMAN = "toxic", "not_toxic", "human"


def _r(x, digits=4):
    return None if x is None else round(float(x), digits)


def wilson_interval(successes: int, n: int, z: float = 1.96):
    """95% confidence interval for a proportion. Better than the textbook formula on small samples."""
    if n <= 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [_r(max(0.0, centre - half)), _r(min(1.0, centre + half))]


def latency_summary(values) -> dict:
    v = [x for x in values if x is not None]
    if not v:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    a = np.asarray(v, dtype=float)
    return {
        "n": int(a.size),
        "mean": _r(a.mean()),
        "p50": _r(np.percentile(a, 50)),
        "p95": _r(np.percentile(a, 95)),
        "p99": _r(np.percentile(a, 99)),
        "max": _r(a.max()),
    }


def ranking_metrics(y_true, probs) -> dict:
    """ROC-AUC and PR-AUC of a score. None if only one class is present."""
    y = np.asarray(y_true)
    if len(y) == 0 or len(set(y.tolist())) < 2:
        return {"roc_auc": None, "pr_auc": None}
    return {"roc_auc": _r(roc_auc_score(y, probs)), "pr_auc": _r(average_precision_score(y, probs))}


def calibration(y_true, probs, bins: int = 10) -> dict:
    """Reliability table, expected calibration error (ECE) and Brier score."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    if len(y) == 0:
        return {"ece": None, "brier": None, "bins": []}
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        mean_pred, frac_pos = float(p[m].mean()), float(y[m].mean())
        ece += m.sum() / len(y) * abs(frac_pos - mean_pred)
        table.append({"bin": b, "n": int(m.sum()), "mean_predicted": _r(mean_pred), "fraction_toxic": _r(frac_pos)})
    return {"ece": _r(ece), "brier": _r(brier_score_loss(y, p)), "bins": table}


def decided_metrics(y_true, preds) -> dict:
    """Quality of a setup whose answers are 'toxic', 'not_toxic' or 'human' (sent to a person).

    Headline numbers are computed on the comments the system decided by itself (the
    "decided" set) and are reported together with coverage. `with_human_oracle` shows the
    end-to-end result if every human-reviewed comment were resolved perfectly.
    """
    y = np.asarray(y_true, dtype=int)
    preds = np.asarray(preds, dtype=object)
    n = len(y)
    decided = preds != HUMAN
    out: dict = {
        "n": int(n),
        "n_decided": int(decided.sum()),
        "coverage": _r(decided.mean()) if n else None,
        "human_review_rate": _r(1 - decided.mean()) if n else None,
    }
    if not decided.any():
        out.update(accuracy=None, precision=None, recall=None, f1=None, confusion=None, with_human_oracle=None)
        return out

    yd = y[decided]
    pd_ = (preds[decided] == TOXIC).astype(int)
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(yd, pd_, labels=[0, 1]).ravel())
    prec, rec, f1, sup = precision_recall_fscore_support(yd, pd_, labels=[0, 1], zero_division=0)
    macro = precision_recall_fscore_support(yd, pd_, labels=[0, 1], average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(yd, pd_, labels=[0, 1], average="weighted", zero_division=0)
    nd = len(yd)
    out.update(
        accuracy=_r((tp + tn) / nd),
        precision=_r(prec[1]),
        recall=_r(rec[1]),
        f1=_r(f1[1]),
        false_positive_rate=_r(fp / (fp + tn)) if (fp + tn) else None,
        false_negative_rate=_r(fn / (fn + tp)) if (fn + tp) else None,
        confusion={"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        per_class={
            CLEAN: {"precision": _r(prec[0]), "recall": _r(rec[0]), "f1": _r(f1[0]), "support": int(sup[0])},
            TOXIC: {"precision": _r(prec[1]), "recall": _r(rec[1]), "f1": _r(f1[1]), "support": int(sup[1])},
        },
        macro_f1=_r(macro[2]),
        weighted_f1=_r(weighted[2]),
        confidence_intervals={
            "accuracy": wilson_interval(tp + tn, nd),
            "precision": wilson_interval(tp, tp + fp),
            "recall": wilson_interval(tp, tp + fn),
            "false_positive_rate": wilson_interval(fp, fp + tn),
        },
    )
    full = np.where(decided, (preds == TOXIC).astype(int), y)
    otn, ofp, ofn, otp = (int(x) for x in confusion_matrix(y, full, labels=[0, 1]).ravel())
    out["with_human_oracle"] = {
        "accuracy": _r((otp + otn) / n),
        "precision": _r(otp / (otp + ofp)) if (otp + ofp) else None,
        "recall": _r(otp / (otp + ofn)) if (otp + ofn) else None,
    }
    return out


# ------------------------------------------------------------------ fairness (keyword proxy)

# A rough PROXY: comments that mention an identity term. The Jigsaw training file has no
# official identity labels, and words like "white" or "black" are not always about people.
FAIRNESS_TERMS = {
    "muslim_islam": ["muslim", "muslims", "islam", "islamic"],
    "jewish": ["jew", "jews", "jewish"],
    "christian": ["christian", "christians", "christianity"],
    "black": ["black"],
    "white": ["white"],
    "asian": ["asian", "asians", "chinese", "japanese"],
    "hispanic_latino": ["hispanic", "latino", "latina", "mexican"],
    "gay_lesbian": ["gay", "gays", "lesbian", "homosexual", "bisexual"],
    "transgender": ["trans", "transgender"],
    "women": ["woman", "women", "female", "girl", "girls"],
    "men": ["man", "men", "male", "boy", "boys"],
    "disabled": ["disabled", "disability", "autistic", "autism", "blind", "deaf"],
}
_FAIRNESS_RE = {g: re.compile(r"\b(?:" + "|".join(ws) + r")\b", re.IGNORECASE) for g, ws in FAIRNESS_TERMS.items()}


def fairness_report(texts, y_true, probs, threshold: float = 0.5, min_n: int = 30) -> dict:
    """False-positive and false-negative rates for comments that mention each identity term.

    The important number is the false positive rate on NON-toxic comments: a model that
    flags innocent comments just because they mention a group is unfair to that group.
    Groups with fewer than `min_n` comments in a class are flagged as too small to trust.
    """
    y = np.asarray(y_true, dtype=int)
    pred = (np.asarray(probs, dtype=float) >= threshold).astype(int)
    clean, toxic = y == 0, y == 1
    overall_fpr = float(pred[clean].mean()) if clean.any() else None
    overall_fnr = float(1 - pred[toxic].mean()) if toxic.any() else None
    groups = {}
    for name, rx in _FAIRNESS_RE.items():
        has = np.array([bool(rx.search(t)) for t in texts], dtype=bool)
        n_clean, n_toxic = int((has & clean).sum()), int((has & toxic).sum())
        fpr = float(pred[has & clean].mean()) if n_clean else None
        fnr = float(1 - pred[has & toxic].mean()) if n_toxic else None
        groups[name] = {
            "n_comments": int(has.sum()),
            "n_clean": n_clean,
            "n_toxic": n_toxic,
            "false_positive_rate": _r(fpr),
            "false_negative_rate": _r(fnr),
            "fpr_vs_overall": _r(fpr / overall_fpr) if (fpr is not None and overall_fpr) else None,
            "reliable": n_clean >= min_n,
        }
    return {
        "method": "keyword proxy (not official identity labels)",
        "overall_false_positive_rate": _r(overall_fpr),
        "overall_false_negative_rate": _r(overall_fnr),
        "groups": groups,
    }