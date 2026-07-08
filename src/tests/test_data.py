"""
Tests for the data loader and preprocessing pipeline.

Run with:
    pytest src/tests/test_data.py -v
"""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids.data.loader import load_nslkdd, preprocess
from ids.data.features import FEATURE_NAMES, CATEGORICAL_FEATURES


class TestLoadNSLKDD:
    def test_train_shape(self):
        X, y = load_nslkdd("train", label_mode="binary")
        assert X.shape[1] == 41, "Expected 41 features"
        assert len(X) == len(y), "X and y must have the same number of rows"
        assert len(X) > 0, "Training set must not be empty"

    def test_test_shape(self):
        X, y = load_nslkdd("test", label_mode="binary")
        assert X.shape[1] == 41
        assert len(X) == len(y)

    def test_binary_labels(self):
        _, y = load_nslkdd("train", label_mode="binary")
        assert set(y.unique()).issubset({0, 1}), "Binary labels must be 0 or 1"

    def test_multiclass_labels(self):
        _, y = load_nslkdd("train", label_mode="multiclass")
        expected = {"normal", "dos", "probe", "r2l", "u2r"}
        assert set(y.unique()).issubset(expected | {"unknown"}), \
            f"Unexpected multiclass labels: {set(y.unique()) - expected}"

    def test_raw_labels_are_strings(self):
        _, y = load_nslkdd("train", label_mode="raw")
        # Pandas may use object or StringDtype depending on version
        assert y.dtype == object or hasattr(y.dtype, "na_value"), \
            "Raw labels should be a string-like dtype"

    def test_feature_names_match_columns(self):
        X, _ = load_nslkdd("train")
        assert list(X.columns) == FEATURE_NAMES

    def test_categorical_columns_present(self):
        X, _ = load_nslkdd("train")
        for col in CATEGORICAL_FEATURES:
            assert col in X.columns


class TestPreprocess:
    def setup_method(self):
        self.X_train_raw, self.y_train = load_nslkdd("train")
        self.X_test_raw, self.y_test = load_nslkdd("test")

    def test_output_shapes_match(self):
        X_tr, X_te, _ = preprocess(self.X_train_raw, self.X_test_raw)
        assert X_tr.shape == (len(self.X_train_raw), 41)
        assert X_te.shape == (len(self.X_test_raw), 41)

    def test_output_is_numeric(self):
        X_tr, X_te, _ = preprocess(self.X_train_raw, self.X_test_raw)
        assert X_tr.dtype in (np.float32, np.float64)
        assert X_te.dtype in (np.float32, np.float64)

    def test_scaling_bounds(self):
        X_tr, X_te, _ = preprocess(self.X_train_raw, self.X_test_raw, scale=True)
        # Training data must be in [0, 1] after MinMax scaling
        assert X_tr.min() >= 0.0 - 1e-9
        assert X_tr.max() <= 1.0 + 1e-9

    def test_no_nans(self):
        X_tr, X_te, _ = preprocess(self.X_train_raw, self.X_test_raw)
        assert not np.isnan(X_tr).any(), "NaNs in training set after preprocessing"
        assert not np.isnan(X_te).any(), "NaNs in test set after preprocessing"

    def test_without_test_set(self):
        X_tr, X_te, _ = preprocess(self.X_train_raw)
        assert X_te is None
