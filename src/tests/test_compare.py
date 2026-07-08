"""
Tests for the comparison utilities.

Run with:
    pytest src/tests/test_compare.py -v
"""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids.evaluation.compare import compare_solvers, print_comparison
from ids.models.base import IDSBase


# ── Minimal stub solver for testing ──────────────────────────────────────────

class _AlwaysAttack(IDSBase):
    name = "AlwaysAttack"

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.ones(len(X), dtype=int)


class _AlwaysNormal(IDSBase):
    name = "AlwaysNormal"

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


@pytest.fixture
def stub_dataset():
    rng = np.random.default_rng(1)
    X = rng.random((50, 41))
    y = rng.integers(0, 2, size=50)
    return X, y


class TestCompareSolvers:
    def test_returns_one_result_per_solver(self, stub_dataset):
        X, y = stub_dataset
        solvers = [_AlwaysAttack(), _AlwaysNormal()]
        results = compare_solvers(solvers, X, y)
        assert len(results) == 2

    def test_result_has_name(self, stub_dataset):
        X, y = stub_dataset
        results = compare_solvers([_AlwaysAttack()], X, y)
        assert results[0]["name"] == "AlwaysAttack"

    def test_always_attack_recall_is_one(self, stub_dataset):
        X, y = stub_dataset
        results = compare_solvers([_AlwaysAttack()], X, y)
        assert results[0]["recall"] == pytest.approx(1.0)

    def test_always_attack_fpr_is_one(self, stub_dataset):
        X, y = stub_dataset
        results = compare_solvers([_AlwaysAttack()], X, y)
        assert results[0]["fpr"] == pytest.approx(1.0)

    def test_print_comparison_runs(self, stub_dataset, capsys):
        X, y = stub_dataset
        results = compare_solvers([_AlwaysAttack(), _AlwaysNormal()], X, y)
        print_comparison(results)   # should not raise
        captured = capsys.readouterr()
        assert "AlwaysAttack" in captured.out
        assert "AlwaysNormal" in captured.out

    def test_empty_results(self, capsys):
        print_comparison([])
        captured = capsys.readouterr()
        assert "No results" in captured.out
