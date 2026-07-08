"""
Tests for the evaluation metrics module.

These are pure unit tests — no dataset loading required.

Run with:
    pytest src/tests/test_metrics.py -v
"""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids.evaluation.metrics import (
    accuracy,
    f1_score,
    false_positive_rate,
    full_report,
    precision,
    recall,
)


# ── Known-value fixtures ──────────────────────────────────────────────────────
#
#   y_true = [1, 1, 0, 0, 1, 0, 1, 0]
#   y_pred = [1, 0, 1, 0, 1, 0, 0, 0]
#
#   TP=2  FN=2  FP=1  TN=3
#   accuracy  = (2+3)/8 = 0.625
#   precision = 2/(2+1) ≈ 0.667
#   recall    = 2/(2+2) = 0.5
#   fpr       = 1/(1+3) = 0.25
#   f1        = 2*p*r/(p+r) ≈ 0.571

Y_TRUE = np.array([1, 1, 0, 0, 1, 0, 1, 0])
Y_PRED = np.array([1, 0, 1, 0, 1, 0, 0, 0])


class TestMetrics:
    def test_accuracy(self):
        assert accuracy(Y_TRUE, Y_PRED) == pytest.approx(5 / 8)

    def test_precision(self):
        assert precision(Y_TRUE, Y_PRED) == pytest.approx(2 / 3)

    def test_recall(self):
        assert recall(Y_TRUE, Y_PRED) == pytest.approx(2 / 4)

    def test_fpr(self):
        assert false_positive_rate(Y_TRUE, Y_PRED) == pytest.approx(1 / 4)

    def test_f1(self):
        p = 2 / 3
        r = 2 / 4
        expected = 2 * p * r / (p + r)
        assert f1_score(Y_TRUE, Y_PRED) == pytest.approx(expected)

    def test_perfect_predictions(self):
        y = np.array([1, 0, 1, 0])
        assert accuracy(y, y) == 1.0
        assert precision(y, y) == 1.0
        assert recall(y, y) == 1.0
        assert false_positive_rate(y, y) == 0.0
        assert f1_score(y, y) == 1.0

    def test_all_wrong(self):
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([0, 0, 1, 1])
        assert accuracy(y_true, y_pred) == 0.0
        assert recall(y_true, y_pred) == 0.0
        assert false_positive_rate(y_true, y_pred) == 1.0

    def test_all_predicted_attack(self):
        """If we predict everything as attack, FPR should be 1.0 and recall 1.0."""
        y_true = np.array([1, 0, 1, 0, 0])
        y_pred = np.ones(5, dtype=int)
        assert recall(y_true, y_pred) == 1.0
        assert false_positive_rate(y_true, y_pred) == 1.0

    def test_no_predicted_attacks(self):
        """If we predict everything as normal, recall should be 0."""
        y_true = np.array([1, 0, 1, 0])
        y_pred = np.zeros(4, dtype=int)
        assert recall(y_true, y_pred) == 0.0
        assert precision(y_true, y_pred) == 0.0  # TP=FP=0 → 0 by convention

    def test_full_report_keys(self):
        report = full_report(Y_TRUE, Y_PRED)
        expected_keys = {"accuracy", "precision", "recall", "fpr", "f1",
                         "tp", "fp", "tn", "fn", "n_samples"}
        assert expected_keys == set(report.keys())

    def test_full_report_confusion_counts(self):
        report = full_report(Y_TRUE, Y_PRED)
        assert report["tp"] == 2
        assert report["fp"] == 1
        assert report["tn"] == 3
        assert report["fn"] == 2
        assert report["n_samples"] == 8
