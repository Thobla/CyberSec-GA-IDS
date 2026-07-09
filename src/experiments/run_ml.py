"""
experiments/run_ml.py — Train and evaluate the ML-based IDS.

Run with:
    python -m experiments.run_ml
or:
    python src/experiments/run_ml.py
"""

import sys
from pathlib import Path

# Make sure the src/ directory is on the path when run directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids.data.loader import load_nslkdd, preprocess
from ids.evaluation.metrics import full_report
from ids.models.ml_ids import MLBasedIDS
from ids.utils.logging import get_logger

log = get_logger("run_ml")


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
    log.info("Fitting MLBasedIDS …")
    model = MLBasedIDS(random_state=0)
    model.fit(X_train, y_train.values)  # type: ignore[arg-type]

    # ── Evaluate ──────────────────────────────────────────────────────────────
    log.info("Evaluating on test set …")
    y_pred = model.predict(X_test)  # type: ignore[arg-type]
    report = full_report(y_test.values, y_pred)

    print("\n=== ML Baseline Results (KDDTest+) ===")
    for k, v in report.items():
        if isinstance(v, float):
            print(f"  {k:12s}: {v:.4f}")
        else:
            print(f"  {k:12s}: {v}")


if __name__ == "__main__":
    main()
