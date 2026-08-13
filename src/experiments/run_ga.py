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

from ids.data.loader import load_nslkdd
from ids.evaluation.metrics import full_report
from ids.models.ga_ids import GABasedIDS
from ids.utils.logging import get_logger

log = get_logger("run_ga")


def main() -> None:
    # ── Load data ─────────────────────────────────────────────────────────────
    # NOTE: GABasedIDS must be trained/evaluated on the *raw* (unscaled,
    # unencoded) feature matrix, not the output of ids.data.loader.preprocess().
    # Its gene thresholds (RangeGene/RateGene) are defined in raw units from
    # gene_schema.json (e.g. duration in [0, 65535]), and CategoryGene compares
    # against literal category strings (e.g. "tcp"). Passing the MinMax-scaled
    # / label-encoded output of preprocess() would silently break every gene
    # comparison (see GABasedIDS/FitnessEvaluator docstrings).
    log.info("Loading NSL-KDD training split (raw features) …")
    X_train_raw, y_train = load_nslkdd("train", label_mode="binary")

    log.info("Loading NSL-KDD test split (raw features) …")
    X_test_raw, y_test = load_nslkdd("test", label_mode="binary")

    X_train = X_train_raw.values
    X_test = X_test_raw.values

    # ── Train ─────────────────────────────────────────────────────────────────
    log.info("Fitting GABasedIDS (this may take a while) …")
    model = GABasedIDS(
        population_size=100,
        n_generations=50,
        mutations_per_gen=100,
        crossovers_per_gen=20,
        # 0.5 (evaluated on real NSL-KDD data during development) produces
        # overly-restrictive AND-conjunctions (too many included features)
        # that yield near-zero fitness; 0.15 was empirically validated to
        # work well — see docs/ga_implementation_summary.md.
        feat_initial_inclusion_rate=0.15,
        mutation_inclusion_rate=0.2,
        mutation_exclusion_rate=0.3,
        fitness_alpha=0.3,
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
    curve = model.convergence_curve()
    print(f"\nConvergence (best fitness per generation): {curve}")


if __name__ == "__main__":
    main()
