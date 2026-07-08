"""
experiments/run_ga.py — Train and evaluate the GA-based IDS.

Run with:
    python -m experiments.run_ga
or:
    python src/experiments/run_ga.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids.data.loader import load_nslkdd, preprocess
from ids.evaluation.metrics import full_report
from ids.models.ga_ids import GABasedIDS
from ids.utils.logging import get_logger

log = get_logger("run_ga")


def main() -> None:
    # ── Load data ─────────────────────────────────────────────────────────────
    log.info("Loading NSL-KDD training split …")
    X_train_raw, y_train = load_nslkdd("train", label_mode="binary")

    log.info("Loading NSL-KDD test split …")
    X_test_raw, y_test = load_nslkdd("test", label_mode="binary")

    # ── Preprocess ────────────────────────────────────────────────────────────
    log.info("Preprocessing (encoding + scaling) …")
    X_train, X_test, _ = preprocess(X_train_raw, X_test_raw)

    # ── Train ─────────────────────────────────────────────────────────────────
    log.info("Fitting GABasedIDS (this may take a while) …")
    model = GABasedIDS(
        population_size=100,
        n_generations=50,
        crossover_rate=0.8,
        mutation_rate=0.1,
        tournament_size=3,
        random_state=42,
    )
    model.fit(X_train, y_train.values)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    log.info("Evaluating on test set …")
    y_pred = model.predict(X_test)
    report = full_report(y_test.values, y_pred)

    print("\n=== GA-based IDS Results (KDDTest+) ===")
    for k, v in report.items():
        if isinstance(v, float):
            print(f"  {k:12s}: {v:.4f}")
        else:
            print(f"  {k:12s}: {v}")

    # ── Convergence curve ─────────────────────────────────────────────────────
    try:
        curve = model.convergence_curve()
        print(f"\nConvergence (best fitness per generation): {curve}")
    except NotImplementedError:
        pass


if __name__ == "__main__":
    main()
