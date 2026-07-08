# IDS Project — NSL-KDD

Genetic algorithm–based intrusion detection with an ML baseline, built on the NSL-KDD dataset.

## Directory structure

```
src/
├── ids/                        ← core package
│   ├── data/
│   │   ├── features.py         ← feature names, categorical values, attack mappings
│   │   └── loader.py           ← load_nslkdd(), preprocess()
│   ├── models/
│   │   ├── base.py             ← IDSBase abstract class (fit / predict interface)
│   │   ├── ml_ids.py           ← TODO Phase 3: ML baseline
│   │   └── ga_ids.py           ← TODO Phase 4: GA-based detector
│   ├── evaluation/
│   │   ├── metrics.py          ← accuracy, precision, recall, FPR, F1, full_report
│   │   └── compare.py          ← compare_solvers(), print_comparison()
│   └── utils/
│       └── logging.py          ← get_logger()
├── experiments/
│   ├── run_ml.py               ← train + evaluate ML IDS
│   ├── run_ga.py               ← train + evaluate GA IDS
│   └── compare.py              ← run both and print side-by-side table
├── tests/
│   ├── test_data.py            ← loader and preprocessing tests
│   ├── test_models.py          ← interface contract + NotImplementedError guards
│   ├── test_metrics.py         ← metric unit tests (no dataset needed)
│   └── test_compare.py         ← comparison utility tests
├── nslkdd/                     ← dataset (not committed)
└── requirements.txt
```

## Setup

```bash
pip install -r src/requirements.txt
```

## Running tests

```bash
# From the repo root
pytest src/tests/ -v
```

Metric tests and interface tests run immediately (no dataset / implementation needed).  
Data tests require the NSL-KDD files to be present in `src/nslkdd/`.

## Running experiments

```bash
# After implementing Phase 3
python src/experiments/run_ml.py

# After implementing Phase 4
python src/experiments/run_ga.py

# Side-by-side comparison
python src/experiments/compare.py
```

## Implementation guide

### Phase 3 — ML baseline (`ids/models/ml_ids.py`)

1. Import a scikit-learn estimator (e.g. `RandomForestClassifier`).
2. Instantiate and fit it inside `fit()`. Store as `self._model`.
3. Call `self._model.predict(X)` inside `predict()` and return the result as `int`.

### Phase 4 — GA-based IDS (`ids/models/ga_ids.py`)

Two chromosome representations to consider (see `plan.md`):

| Option | Chromosome | Fitness |
|--------|-----------|---------|
| A — Rule-based | conditions on feature thresholds | detection rate − α × FPR |
| B — Feature selector | binary mask of length 41 | F1 of subset fed to a simple classifier |

Use the [DEAP](https://deap.readthedocs.io/) library.  
Store the best individual in `self._best_individual` and the logbook in `self.logbook`.

## Metrics legend

| Metric | Formula | Goal |
|--------|---------|------|
| Accuracy | (TP+TN)/N | ↑ |
| Precision | TP/(TP+FP) | ↑ |
| Recall (DR) | TP/(TP+FN) | ↑ |
| FPR | FP/(FP+TN) | ↓ |
| F1 | 2·P·R/(P+R) | ↑ |
