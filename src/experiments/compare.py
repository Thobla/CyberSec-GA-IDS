"""
experiments/compare.py — Run both solvers and print a side-by-side comparison.

Run with:
    python -m experiments.compare
or:
    python src/experiments/compare.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids.data.loader import load_nslkdd, preprocess
from ids.evaluation.compare import compare_solvers, print_comparison
from ids.models.ga_ids import GABasedIDS
from ids.models.ml_ids import MLBasedIDS
from ids.utils.logging import get_logger

log = get_logger("compare")


def main() -> None:
    # ── Load and preprocess ───────────────────────────────────────────────────
    log.info("Loading data …")
    X_train_raw, y_train = load_nslkdd("train", label_mode="binary")
    X_test_raw,  y_test  = load_nslkdd("test",  label_mode="binary")
    X_train, X_test, _   = preprocess(X_train_raw, X_test_raw)

    y_train_arr = y_train.values
    y_test_arr  = y_test.values

    # ── Fit both solvers ──────────────────────────────────────────────────────
    ml_model = MLBasedIDS(random_state=42)
    log.info("Fitting ML baseline …")
    ml_model.fit(X_train, y_train_arr)

    ga_model = GABasedIDS(
        population_size=100,
        n_generations=50,
        random_state=42,
    )
    log.info("Fitting GA-based IDS …")
    ga_model.fit(X_train, y_train_arr)

    # ── Compare ───────────────────────────────────────────────────────────────
    results = compare_solvers([ml_model, ga_model], X_test, y_test_arr)
    print_comparison(results)


if __name__ == "__main__":
    main()
