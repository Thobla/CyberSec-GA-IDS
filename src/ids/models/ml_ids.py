"""
ML-based IDS — baseline classifier.

TODO (Phase 3): Implement this class.

Your job
--------
Fill in ``fit`` and ``predict`` below.  Suggested approach (from plan.md):
  - Train a Decision Tree or Random Forest from scikit-learn.
  - Store the fitted model as ``self._model``.
  - Use ``self._model.predict(X)`` inside ``predict``.

Feel free to add hyperparameters to ``__init__`` (e.g. ``n_estimators``).
"""

from __future__ import annotations

import numpy as np

from ids.models.base import IDSBase

from sklearn.ensemble import RandomForestClassifier


class MLBasedIDS(IDSBase):
    """Scikit-learn classifier used as the ML baseline.

    Parameters
    ----------
    random_state : int
        Seed for reproducibility.

    Example
    -------
    >>> model = MLBasedIDS(random_state=42)
    >>> model.fit(X_train, y_train)
    >>> predictions = model.predict(X_test)
    """

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state
        self._model = None  # set during fit()
        self.m_features = 15
        self.n_estimators = 50
        self.n_jobs = 6

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLBasedIDS":
        """Train the ML classifier.

        Hints
        -----
        - Import your chosen estimator from sklearn (e.g. RandomForestClassifier).
        - Instantiate it with ``random_state=self.random_state``.
        - Call ``.fit(X, y)`` on it and store as ``self._model``.
        - Return ``self``.
        """
        self._model = RandomForestClassifier(
            max_features=self.m_features,  # type: ignore[arg-type]
            random_state=self.random_state,
            n_estimators=self.n_estimators,
        )
        print("X: ", X)
        print("y: ", y)
        self._model.fit(X, y)
        return self

    # ── TODO: implement predict ───────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary predictions.

        Hints
        -----
        - Check that ``self._model`` is not None (raise RuntimeError otherwise).
        - Return ``self._model.predict(X).astype(int)``.
        """
        if self._model is None:
            raise AttributeError("Model not defined")
        return self._model.predict(X).astype(int)
