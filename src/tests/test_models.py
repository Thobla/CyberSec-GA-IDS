"""
Tests for the IDS model interface and ML baseline.

These tests verify:
1. Both solvers correctly implement the IDSBase interface.
2. Before implementation, calling fit/predict raises NotImplementedError.
3. After implementation (Phase 3), a stub that always predicts 1 satisfies
   the interface contract — replace the stub with your real model.

Run with:
    pytest src/tests/test_models.py -v
"""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids.models.base import IDSBase
from ids.models.ml_ids import MLBasedIDS
from ids.models.ga_ids import GABasedIDS


# ── Shared fixtures ───────────────────────────────────────────────────────────

@pytest.fixture
def tiny_dataset():
    """A tiny synthetic dataset: 20 samples, 41 features, binary labels."""
    rng = np.random.default_rng(0)
    X = rng.random((20, 41))
    y = rng.integers(0, 2, size=20)
    return X, y


# ── Interface contract tests ──────────────────────────────────────────────────

class TestIDSBaseInterface:
    """Verify that both model classes satisfy the IDSBase contract."""

    def test_ml_ids_is_ids_base(self):
        assert issubclass(MLBasedIDS, IDSBase)

    def test_ga_ids_is_ids_base(self):
        assert issubclass(GABasedIDS, IDSBase)

    def test_ml_ids_has_name(self):
        assert isinstance(MLBasedIDS.name, str) and len(MLBasedIDS.name) > 0

    def test_ga_ids_has_name(self):
        assert isinstance(GABasedIDS.name, str) and len(GABasedIDS.name) > 0

    def test_ml_ids_fit_returns_self(self, tiny_dataset):
        """Once implemented, fit() must return the model itself."""
        X, y = tiny_dataset
        model = MLBasedIDS()
        try:
            result = model.fit(X, y)
            assert result is model, "fit() must return self"
        except NotImplementedError:
            pytest.skip("MLBasedIDS.fit() not yet implemented")

    def test_ga_ids_fit_returns_self(self, tiny_dataset):
        X, y = tiny_dataset
        model = GABasedIDS(population_size=10, n_generations=2)
        try:
            result = model.fit(X, y)
            assert result is model, "fit() must return self"
        except NotImplementedError:
            pytest.skip("GABasedIDS.fit() not yet implemented")

    def test_ml_ids_predict_output_shape(self, tiny_dataset):
        """Once implemented, predict() must return array of length n_samples."""
        X, y = tiny_dataset
        model = MLBasedIDS()
        try:
            model.fit(X, y)
            y_pred = model.predict(X)
            assert y_pred.shape == (len(X),), "predict() must return 1-D array"
        except NotImplementedError:
            pytest.skip("MLBasedIDS not yet implemented")

    def test_ga_ids_predict_output_shape(self, tiny_dataset):
        X, y = tiny_dataset
        model = GABasedIDS(population_size=10, n_generations=2)
        try:
            model.fit(X, y)
            y_pred = model.predict(X)
            assert y_pred.shape == (len(X),), "predict() must return 1-D array"
        except NotImplementedError:
            pytest.skip("GABasedIDS not yet implemented")

    def test_ml_ids_predict_binary_values(self, tiny_dataset):
        """predict() must only return 0 or 1."""
        X, y = tiny_dataset
        model = MLBasedIDS()
        try:
            model.fit(X, y)
            y_pred = model.predict(X)
            assert set(y_pred).issubset({0, 1}), "Predictions must be 0 or 1"
        except NotImplementedError:
            pytest.skip("MLBasedIDS not yet implemented")

    def test_ga_ids_predict_binary_values(self, tiny_dataset):
        X, y = tiny_dataset
        model = GABasedIDS(population_size=10, n_generations=2)
        try:
            model.fit(X, y)
            y_pred = model.predict(X)
            assert set(y_pred).issubset({0, 1}), "Predictions must be 0 or 1"
        except NotImplementedError:
            pytest.skip("GABasedIDS not yet implemented")


# ── Pre-implementation guard tests ────────────────────────────────────────────

class TestNotYetImplemented:
    """These tests confirm the stubs raise NotImplementedError as expected."""

    def test_ml_fit_raises(self, tiny_dataset):
        X, y = tiny_dataset
        with pytest.raises(NotImplementedError):
            MLBasedIDS().fit(X, y)

    def test_ml_predict_raises(self, tiny_dataset):
        X, _ = tiny_dataset
        with pytest.raises(NotImplementedError):
            MLBasedIDS().predict(X)

    def test_ga_fit_raises(self, tiny_dataset):
        X, y = tiny_dataset
        with pytest.raises(NotImplementedError):
            GABasedIDS().fit(X, y)

    def test_ga_predict_raises(self, tiny_dataset):
        X, _ = tiny_dataset
        with pytest.raises(NotImplementedError):
            GABasedIDS().predict(X)
