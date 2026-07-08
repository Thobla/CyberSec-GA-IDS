"""
NSL-KDD data loader and preprocessor.

Usage
-----
    from ids.data.loader import load_nslkdd, preprocess

    X_train, y_train = load_nslkdd("train")
    X_test, y_test   = load_nslkdd("test")

    X_train_p, X_test_p, encoders = preprocess(X_train, X_test)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from ids.data.features import (
    ATTACK_CATEGORY,
    BINARY_LABEL,
    CATEGORICAL_FEATURES,
    FEATURE_NAMES,
)

# ── Path configuration ────────────────────────────────────────────────────────

_HERE = Path(__file__).resolve().parent
# Adjust this if you move the nslkdd folder relative to this file
_DATA_DIR = _HERE.parent.parent / "nslkdd"

_FILES: dict[str, Path] = {
    "train":         _DATA_DIR / "KDDTrain+.txt",
    "train_20pct":   _DATA_DIR / "KDDTrain+_20Percent.txt",
    "test":          _DATA_DIR / "KDDTest+.txt",
    "test_21":       _DATA_DIR / "KDDTest-21.txt",
}

# ── Column layout ─────────────────────────────────────────────────────────────

# Raw file columns: 41 features + label + difficulty score
_COLUMNS = FEATURE_NAMES + ["label", "difficulty"]

# ── Public API ────────────────────────────────────────────────────────────────

LabelMode = Literal["binary", "multiclass", "raw"]


def load_nslkdd(
    split: Literal["train", "train_20pct", "test", "test_21"] = "train",
    label_mode: LabelMode = "binary",
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load a NSL-KDD split and return (X, y).

    Parameters
    ----------
    split:
        Which file to load. One of ``"train"``, ``"train_20pct"``,
        ``"test"``, ``"test_21"``.
    label_mode:
        How to encode the target label.

        - ``"binary"``     — 0 = normal, 1 = attack  *(default)*
        - ``"multiclass"`` — 5 categories: normal / dos / probe / r2l / u2r
        - ``"raw"``        — original string label (e.g. ``"neptune"``)

    Returns
    -------
    X : pd.DataFrame  — shape (n_samples, 41), all features as raw strings/ints
    y : pd.Series     — target labels
    """
    path = _FILES[split]
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}\n"
            f"Expected dataset directory: {_DATA_DIR}"
        )

    df = pd.read_csv(path, header=None, names=_COLUMNS)
    df = df.drop(columns=["difficulty"])

    X = df[FEATURE_NAMES].copy()
    raw_labels = df["label"].str.lower().str.strip()

    if label_mode == "raw":
        y = raw_labels
    elif label_mode == "multiclass":
        y = raw_labels.map(ATTACK_CATEGORY)
        unknown = y.isna()
        if unknown.any():
            unknown_labels = raw_labels[unknown].unique().tolist()
            print(f"[loader] Warning: unmapped labels treated as 'unknown': {unknown_labels}")
            y = y.fillna("unknown")
    elif label_mode == "binary":
        y = raw_labels.map(BINARY_LABEL)
        unknown = y.isna()
        if unknown.any():
            unknown_labels = raw_labels[unknown].unique().tolist()
            print(f"[loader] Warning: unmapped labels treated as attack (1): {unknown_labels}")
            y = y.fillna(1).astype(int)
    else:
        raise ValueError(f"Unknown label_mode: {label_mode!r}")

    return X, y


def preprocess(
    X_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame] = None,
    scale: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
    """Encode categoricals and optionally scale numeric features.

    Fits encoders/scaler on ``X_train`` only, then applies the same
    transformation to ``X_test`` (no data leakage).

    Parameters
    ----------
    X_train : pd.DataFrame  — training features from ``load_nslkdd``
    X_test  : pd.DataFrame  — test features (optional)
    scale   : bool          — apply MinMax scaling to numeric columns

    Returns
    -------
    X_train_processed : np.ndarray
    X_test_processed  : np.ndarray or None
    encoders          : dict with keys ``"label_encoders"`` and ``"scaler"``
    """
    X_train = X_train.copy()
    X_test = X_test.copy() if X_test is not None else None

    label_encoders: dict[str, LabelEncoder] = {}

    # ── Encode categorical columns ────────────────────────────────────────────
    for col in CATEGORICAL_FEATURES:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col].astype(str))
        if X_test is not None:
            # Handle unseen categories gracefully
            known = set(le.classes_)
            X_test[col] = X_test[col].astype(str).apply(
                lambda v: v if v in known else le.classes_[0]
            )
            X_test[col] = le.transform(X_test[col])
        label_encoders[col] = le

    # Ensure all columns are numeric at this point
    X_train = X_train.astype(float)
    if X_test is not None:
        X_test = X_test.astype(float)

    # ── Scale numeric columns ─────────────────────────────────────────────────
    scaler: Optional[MinMaxScaler] = None
    if scale:
        scaler = MinMaxScaler()
        X_train_arr = scaler.fit_transform(X_train)
        X_test_arr = scaler.transform(X_test) if X_test is not None else None
    else:
        X_train_arr = X_train.values
        X_test_arr = X_test.values if X_test is not None else None

    encoders = {"label_encoders": label_encoders, "scaler": scaler}
    return X_train_arr, X_test_arr, encoders
