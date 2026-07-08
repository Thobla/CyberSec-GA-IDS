"""
Abstract base class for all IDS solvers.

Both MLBasedIDS and GABasedIDS must implement this interface so they
can be evaluated and compared with the same code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class IDSBase(ABC):
    """Common interface for every IDS solver in this project.

    Subclasses must implement ``fit`` and ``predict``.
    Everything else (``score``, ``__repr__``) is provided here.
    """

    # ── Required overrides ────────────────────────────────────────────────────

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "IDSBase":
        """Train (or evolve) the detector on labelled training data.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Pre-processed feature matrix.
        y : np.ndarray, shape (n_samples,)
            Binary labels: 0 = normal, 1 = attack.

        Returns
        -------
        self  — for method chaining.
        """
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary predictions for *X*.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        y_pred : np.ndarray, shape (n_samples,), dtype int
            0 = predicted normal, 1 = predicted attack.
        """
        ...

    # ── Provided helpers ──────────────────────────────────────────────────────

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return accuracy on (X, y).  Override if a different default is wanted."""
        return float(np.mean(self.predict(X) == y))

    @property
    def name(self) -> str:
        """Human-readable solver name — override in subclasses if desired."""
        return self.__class__.__name__

    def __repr__(self) -> str:
        return f"{self.name}()"
