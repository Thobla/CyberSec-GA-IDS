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
from ids.models.ga_ids import GABasedIDS, SequentialCoveringGAIDS
from ids.models.ml_ids import MLBasedIDS
from ids.utils.logging import get_logger

log = get_logger("compare")


def main() -> None:
    # ── Load data ─────────────────────────────────────────────────────────────
    log.info("Loading data …")
    X_train_raw, y_train = load_nslkdd("train", label_mode="binary")
    X_test_raw, y_test = load_nslkdd("test", label_mode="binary")

    y_train_arr = y_train.values
    y_test_arr = y_test.values

    # MLBasedIDS needs encoded + scaled features.
    X_train_ml, X_test_ml, _ = preprocess(X_train_raw, X_test_raw)

    # GABasedIDS needs the raw (unscaled, unencoded) features — its gene
    # thresholds are defined in raw units (see GABasedIDS/FitnessEvaluator
    # docstrings). Passing preprocessed data here would silently break every
    # gene comparison.
    X_train_ga = X_train_raw.values
    X_test_ga = X_test_raw.values

    # ── Fit both solvers ──────────────────────────────────────────────────────
    ml_model = MLBasedIDS(random_state=42)
    log.info("Fitting ML baseline …")
    ml_model.fit(X_train_ml, y_train_arr)

    ga_model = GABasedIDS(
        population_size=100,
        n_generations=50,
        # 0.5 (the class default) produces overly-restrictive
        # AND-conjunctions on real NSL-KDD data that yield near-zero
        # fitness; 0.15 was empirically validated to work well — see
        # docs/ga_implementation_summary.md.
        feat_initial_inclusion_rate=0.15,
        random_state=0,
    )
    log.info("Fitting GA-based IDS …")
    ga_model.fit(X_train_ga, y_train_arr)

    sc_ga_model = SequentialCoveringGAIDS(
        max_rules=5,
        population_size=100,
        n_generations=50,
        random_state=0,
    )
    log.info("Fitting sequential-covering GA-based IDS …")
    sc_ga_model.fit(X_train_ga, y_train_arr)
    log.info("Sequential covering evolved %d rule(s).", len(sc_ga_model.rules_))

    # ── Compare ───────────────────────────────────────────────────────────────
    # Each solver is evaluated against its own matching X_test, then the
    # per-solver result lists are merged before printing — compare_solvers()
    # itself stays solver-agnostic and untouched (it assumes one shared
    # X_test, which no longer holds once GA needs raw and ML needs
    # preprocessed data).
    ml_results = compare_solvers([ml_model], X_test_ml, y_test_arr)
    ga_results = compare_solvers([ga_model, sc_ga_model], X_test_ga, y_test_arr)
    print_comparison(ml_results + ga_results)


if __name__ == "__main__":
    main()
