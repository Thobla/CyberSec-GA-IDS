"""
Side-by-side comparison of multiple IDS solvers.

Usage
-----
    from ids.evaluation.compare import compare_solvers

    results = compare_solvers(
        solvers=[ml_ids, ga_ids],
        X_test=X_test,
        y_test=y_test,
    )
    # results is a list of dicts; print_comparison(results) pretty-prints them.
"""

from __future__ import annotations

from typing import List

import numpy as np

from ids.evaluation.metrics import full_report
from ids.models.base import IDSBase


def compare_solvers(
    solvers: List[IDSBase],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> List[dict]:
    """Evaluate every solver on the same test set.

    Parameters
    ----------
    solvers : list of fitted IDSBase instances
    X_test  : preprocessed test features
    y_test  : ground-truth binary labels

    Returns
    -------
    results : list of dicts — one per solver, with keys:
        ``name``, ``accuracy``, ``precision``, ``recall``, ``fpr``, ``f1``,
        ``tp``, ``fp``, ``tn``, ``fn``, ``n_samples``
    """
    results = []
    for solver in solvers:
        y_pred = solver.predict(X_test)
        report = full_report(y_test, y_pred)
        report["name"] = solver.name
        results.append(report)
    return results


def print_comparison(results: List[dict]) -> None:
    """Pretty-print a comparison table to stdout."""
    if not results:
        print("No results to display.")
        return

    col_width = 12
    header_cols = ["Solver", "Accuracy", "Precision", "Recall", "FPR", "F1"]
    header = "".join(c.ljust(col_width) for c in header_cols)
    separator = "-" * len(header)

    print("\n" + separator)
    print("IDS Solver Comparison")
    print(separator)
    print(header)
    print(separator)

    for r in results:
        row = (
            r["name"].ljust(col_width)
            + f"{r['accuracy']:.4f}".ljust(col_width)
            + f"{r['precision']:.4f}".ljust(col_width)
            + f"{r['recall']:.4f}".ljust(col_width)
            + f"{r['fpr']:.4f}".ljust(col_width)
            + f"{r['f1']:.4f}".ljust(col_width)
        )
        print(row)

    print(separator + "\n")

    # Highlight the winner per metric
    metrics = ["accuracy", "precision", "recall", "f1"]
    print("Best per metric:")
    for m in metrics:
        best = max(results, key=lambda r: r[m])
        print(f"  {m:12s} → {best['name']}  ({best[m]:.4f})")

    # Lower is better for FPR
    best_fpr = min(results, key=lambda r: r["fpr"])
    print(f"  {'fpr':12s} → {best_fpr['name']}  ({best_fpr['fpr']:.4f})  [lower is better]")
    print()
