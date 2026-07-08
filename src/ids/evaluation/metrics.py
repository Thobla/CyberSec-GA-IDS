"""
Evaluation metrics for binary IDS predictions.

All functions follow the convention:
    y_true : array-like of int  — ground truth (0=normal, 1=attack)
    y_pred : array-like of int  — predicted labels

Metrics implemented
-------------------
- accuracy
- precision   (attack class)
- recall / detection rate  (attack class)
- false positive rate (FPR)
- F1 score
- full report dict  (all of the above + confusion matrix counts)
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def _arrays(y_true, y_pred):
    return np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)


def accuracy(y_true, y_pred) -> float:
    """Fraction of correctly classified samples."""
    yt, yp = _arrays(y_true, y_pred)
    return float(np.mean(yt == yp))


def precision(y_true, y_pred) -> float:
    """TP / (TP + FP)  — of samples predicted as attack, how many are real attacks."""
    yt, yp = _arrays(y_true, y_pred)
    tp = int(np.sum((yp == 1) & (yt == 1)))
    fp = int(np.sum((yp == 1) & (yt == 0)))
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall(y_true, y_pred) -> float:
    """TP / (TP + FN)  — detection rate: of real attacks, how many were caught."""
    yt, yp = _arrays(y_true, y_pred)
    tp = int(np.sum((yp == 1) & (yt == 1)))
    fn = int(np.sum((yp == 0) & (yt == 1)))
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def false_positive_rate(y_true, y_pred) -> float:
    """FP / (FP + TN)  — of normal traffic, how much is misclassified as attack."""
    yt, yp = _arrays(y_true, y_pred)
    fp = int(np.sum((yp == 1) & (yt == 0)))
    tn = int(np.sum((yp == 0) & (yt == 0)))
    return fp / (fp + tn) if (fp + tn) > 0 else 0.0


def f1_score(y_true, y_pred) -> float:
    """Harmonic mean of precision and recall."""
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def full_report(y_true, y_pred) -> Dict[str, float | int]:
    """Return all metrics and raw confusion-matrix counts as a dict.

    Keys
    ----
    accuracy, precision, recall, fpr, f1,
    tp, fp, tn, fn, n_samples
    """
    yt, yp = _arrays(y_true, y_pred)
    tp = int(np.sum((yp == 1) & (yt == 1)))
    fp = int(np.sum((yp == 1) & (yt == 0)))
    tn = int(np.sum((yp == 0) & (yt == 0)))
    fn = int(np.sum((yp == 0) & (yt == 1)))
    return {
        "accuracy":  accuracy(yt, yp),
        "precision": precision(yt, yp),
        "recall":    recall(yt, yp),
        "fpr":       false_positive_rate(yt, yp),
        "f1":        f1_score(yt, yp),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n_samples": len(yt),
    }
