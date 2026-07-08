---
title: "Project Template — Documentation"
date: \today
geometry: "left=2.5cm,right=2.5cm,top=2.5cm,bottom=2.5cm"
fontsize: "11pt"
colorlinks: true
urlcolor: blue
linkcolor: black
toc: true
toc-depth: 2
---

# Project Template — Documentation

> **What this document covers:** a detailed walkthrough of every file and design decision in the project scaffold, so you know exactly where to go and what to do at each phase of the project.

---

## 1. Overview

The scaffold sets up a two-solver intrusion detection system (IDS) project built on the **NSL-KDD** dataset. The two solvers are:

| Solver | File | Phase |
|--------|------|-------|
| ML baseline (e.g. Random Forest) | `ids/models/ml_ids.py` | Phase 3 |
| Genetic Algorithm detector | `ids/models/ga_ids.py` | Phase 4 |

Both solvers share the same **interface** (`IDSBase`), meaning they can be trained, evaluated, and compared with identical code. The comparison machinery is already in place — once you implement the solvers, running `experiments/compare.py` will print a side-by-side metrics table with no additional changes.

---

## 2. Directory Structure

```
src/
+-- ids/                         Core Python package
|   +-- __init__.py
|   +-- data/
|   |   +-- __init__.py
|   |   +-- features.py          Static definitions: feature names, categories, attack mappings
|   |   \-- loader.py            Dataset loading and preprocessing functions
|   +-- models/
|   |   +-- __init__.py
|   |   +-- base.py              Abstract base class: IDSBase
|   |   +-- ml_ids.py            ML baseline stub  <-- your work (Phase 3)
|   |   \-- ga_ids.py            GA solver stub    <-- your work (Phase 4)
|   +-- evaluation/
|   |   +-- __init__.py
|   |   +-- metrics.py           Metric functions: accuracy, precision, recall, FPR, F1
|   |   \-- compare.py           Side-by-side comparison of multiple solvers
|   \-- utils/
|       +-- __init__.py
|       \-- logging.py           Thin logging wrapper
+-- experiments/
|   +-- run_ml.py                Train and evaluate the ML IDS alone
|   +-- run_ga.py                Train and evaluate the GA IDS alone
|   \-- compare.py               Run both solvers and print a comparison table
+-- tests/
|   +-- test_data.py             Tests for the data loader and preprocessing
|   +-- test_models.py           Tests for the solver interface contract
|   +-- test_metrics.py          Unit tests for every metric function
|   \-- test_compare.py          Tests for the comparison utilities
+-- docs/
|   \-- template_explanation.md  <- this file
+-- nslkdd/                      NSL-KDD dataset files (provided)
+-- requirements.txt             Python dependencies
\-- README.md                    Quick-start guide
```

---

## 3. The Data Layer (`ids/data/`)

### `features.py`

A pure-data module — no logic, just named constants. It exists so that the rest of the codebase can import feature metadata without hardcoding strings everywhere.

| Constant | Purpose |
|----------|---------|
| `FEATURE_NAMES` | Ordered list of all 41 feature names, matching column order in the raw `.txt` files |
| `CATEGORICAL_FEATURES` | The three features that are strings: `protocol_type`, `service`, `flag` |
| `PROTOCOL_TYPES`, `SERVICES`, `FLAGS` | Known categorical values for each — used for safe encoding |
| `ATTACK_CATEGORY` | Maps every raw attack label (e.g. `"neptune"`) to one of 5 categories: `normal`, `dos`, `probe`, `r2l`, `u2r` |
| `BINARY_LABEL` | Derived from `ATTACK_CATEGORY` — maps every label to `0` (normal) or `1` (attack) |

### `loader.py`

Provides two public functions:

#### `load_nslkdd(split, label_mode)`

Reads one of the four dataset splits from disk and returns `(X, y)` as pandas objects.

| Parameter | Values | Effect |
|-----------|--------|--------|
| `split` | `"train"`, `"train_20pct"`, `"test"`, `"test_21"` | Which file to load |
| `label_mode` | `"binary"` *(default)* | `y` is 0 (normal) or 1 (attack) |
| | `"multiclass"` | `y` is one of: `normal`, `dos`, `probe`, `r2l`, `u2r` |
| | `"raw"` | `y` is the original string label (e.g. `"neptune"`) |

The function strips the difficulty score column (column 43), which is a property of the dataset's sampling and not a network feature.

#### `preprocess(X_train, X_test, scale)`

Encodes categorical columns and optionally scales all numeric columns. Key property: **encoders and the scaler are fit only on `X_train`**, then applied to `X_test`. This prevents data leakage, which would inflate test metrics.

```
X_train_raw, y_train = load_nslkdd("train")
X_test_raw,  y_test  = load_nslkdd("test")

X_train, X_test, encoders = preprocess(X_train_raw, X_test_raw)
# X_train, X_test are now numpy arrays of float64, ready for models
```

Unseen categorical values in the test set (attack types or services not in the training data) are mapped to the first known class rather than raising an error.

---

## 4. The Model Layer (`ids/models/`)

### `base.py` — `IDSBase`

An abstract base class that defines the interface every solver must implement. It inherits from Python's `abc.ABC`.

```python
class IDSBase(ABC):
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "IDSBase": ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray: ...

    def score(self, X, y) -> float: ...   # provided — returns accuracy
    def name(self) -> str: ...            # provided — returns class name
```

**Why an abstract base class?**  
By enforcing a shared interface, the evaluation and comparison code never needs to know which solver it is dealing with. You can pass a list of any `IDSBase` instances to `compare_solvers()` and it just works. This also makes the tests solver-agnostic — the interface contract tests apply equally to both models.

### `ml_ids.py` — `MLBasedIDS` (Phase 3)

A stub with clear `TODO` markers. It stores configuration in `__init__` (currently just `random_state`) and leaves `fit` and `predict` as `NotImplementedError`. The docstring hints explain the expected implementation: import a scikit-learn estimator, fit it, store it as `self._model`, and return predictions from it.

### `ga_ids.py` — `GABasedIDS` (Phase 4)

A more elaborate stub. All standard GA hyperparameters are pre-wired in `__init__`:

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `population_size` | 100 | Number of individuals per generation |
| `n_generations` | 50 | Maximum generations |
| `crossover_rate` | 0.8 | Probability of crossover between two individuals (`cx_pb` in DEAP) |
| `mutation_rate` | 0.1 | Per-gene mutation probability (`mut_pb` / `ind_pb` in DEAP) |
| `tournament_size` | 3 | Tournament selection size |
| `random_state` | 42 | DEAP RNG seed |

Two storage attributes are reserved: `self._best_individual` (the result of evolution) and `self.logbook` (DEAP's statistics log, used for convergence plots). The `convergence_curve()` helper is stubbed to extract per-generation best fitness from the logbook once you have one.

The docstring describes both chromosome representation options from `plan.md` (rule-based vs. feature selector) to remind you of the design choice you need to make before starting Phase 4.

---

## 5. The Evaluation Layer (`ids/evaluation/`)

### `metrics.py`

Implements every metric from scratch using only numpy — no scikit-learn dependency for evaluation. This is intentional: it keeps the metric definitions transparent and testable with known values.

All functions accept array-like inputs and follow the convention `(y_true, y_pred)`:

| Function | Formula | Notes |
|----------|---------|-------|
| `accuracy` | (TP+TN) / N | Overall correctness |
| `precision` | TP / (TP+FP) | Of flagged connections, how many are real attacks |
| `recall` | TP / (TP+FN) | Also called *detection rate* — of real attacks, how many were caught |
| `false_positive_rate` | FP / (FP+TN) | Of normal traffic, how much is wrongly flagged |
| `f1_score` | 2·P·R / (P+R) | Harmonic mean of precision and recall |
| `full_report` | all of the above + TP/FP/TN/FN counts | Returns a dict, used by experiments |

All division-by-zero cases return `0.0` by convention (consistent with scikit-learn's `zero_division=0`).

### `compare.py`

Provides two functions:

**`compare_solvers(solvers, X_test, y_test)`**  
Iterates over a list of fitted `IDSBase` instances, calls `predict()` on each, and returns a list of result dicts (one per solver). Each dict contains the solver name plus the full metrics report.

**`print_comparison(results)`**  
Formats the results as an aligned table and prints it. Also highlights the best solver per metric. Example output:

```
------------------------------------------------------------
IDS Solver Comparison
------------------------------------------------------------
Solver      Accuracy    Precision   Recall      FPR         F1
------------------------------------------------------------
ML Baseline 0.9312      0.9541      0.9601      0.0891      0.9570
GA-based IDS 0.9187     0.9312      0.9489      0.1021      0.9399
------------------------------------------------------------

Best per metric:
  accuracy     -> ML Baseline  (0.9312)
  precision    -> ML Baseline  (0.9541)
  recall       -> ML Baseline  (0.9601)
  f1           -> ML Baseline  (0.9570)
  fpr          -> ML Baseline  (0.0891)  [lower is better]
```

---

## 6. Experiment Scripts (`experiments/`)

These are standalone runnable scripts. Each adds `src/` to `sys.path` so they work when run directly with `python` without installing the package.

| Script | Purpose |
|--------|---------|
| `run_ml.py` | Loads data, preprocesses, fits `MLBasedIDS`, prints `full_report` |
| `run_ga.py` | Same for `GABasedIDS` — also attempts to print the convergence curve |
| `compare.py` | Fits both solvers and calls `print_comparison()` |

All three use `get_logger()` for timestamped progress messages so you can see which step is running and how long it takes.

---

## 7. Tests (`tests/`)

The test suite is designed to be useful at **all stages** of the project. Tests that require implementations skip gracefully using `pytest.skip()` rather than failing, so `pytest tests/` always gives a clean result.

### `test_metrics.py` — 14 tests, always runnable

Pure unit tests. Each metric is tested with a hand-computed example:

```
y_true = [1, 1, 0, 0, 1, 0, 1, 0]
y_pred = [1, 0, 1, 0, 1, 0, 0, 0]

TP=2  FP=1  TN=3  FN=2
```

Edge cases covered: all predicted attack, all predicted normal, perfect predictions, all wrong.

### `test_data.py` — 12 tests, requires the NSL-KDD files

Verifies the loader produces correct shapes, dtypes, and label ranges. Also checks that preprocessing produces float arrays with no NaNs and that the scaler bounds `[0, 1]` hold on training data.

### `test_models.py` — 17 tests, mix of always-runnable and skip-until-implemented

- **Always run:** interface membership (`issubclass`), name attribute present, `NotImplementedError` guards (these *confirm* your stubs raise correctly before you implement them)
- **Skip until implemented:** `fit()` returns `self`, `predict()` returns the right shape and binary values

The skipped tests become active automatically the moment you replace `raise NotImplementedError(...)` with real code.

### `test_compare.py` — 6 tests, uses stub solvers

Uses two minimal inner solvers (`_AlwaysAttack`, `_AlwaysNormal`) to test the comparison machinery without depending on real implementations. Verifies result structure, known metric values (always-attack has recall=1, FPR=1), and that `print_comparison` produces output containing solver names.

---

## 8. Design Decisions

### Why abstract base class instead of duck typing?

Python would work fine with duck typing, but `IDSBase` provides three concrete benefits here:
1. **Documentation** — the expected signature of `fit` and `predict` is declared in one place.
2. **Enforced contract** — forgetting to implement `predict` raises `TypeError` at instantiation, not a cryptic `AttributeError` at evaluation time.
3. **Test leverage** — interface tests check `issubclass(MLBasedIDS, IDSBase)` once and cover both solvers.

### Why implement metrics from scratch instead of using scikit-learn?

- It keeps the metric definitions visible and auditable — important in a security context.
- The metric tests verify exact formula correctness with hand-computed values.
- It removes the risk of scikit-learn's `average` parameter choices silently affecting results.

### Why MinMax scaling instead of standard (z-score) scaling?

NSL-KDD contains features with extreme outliers (e.g. `src_bytes` can be in the millions). MinMax is more appropriate when the GA uses numeric thresholds on feature values, because the bounds `[0, 1]` are meaningful and stable. If you prefer z-score scaling you can swap `MinMaxScaler` for `StandardScaler` in `loader.py` — the interface is identical.

### Why are hyperparameters in `__init__` and not hardcoded?

The comparison experiment (`experiments/compare.py`) runs both solvers. Keeping hyperparameters as constructor arguments makes it straightforward to run ablations — e.g. varying `population_size` or `n_generations` — without modifying the class or the experiment script.

---

## 9. Implementation Roadmap

### Phase 3 — `MLBasedIDS` (`ids/models/ml_ids.py`)

1. Import your estimator:
   ```python
   from sklearn.ensemble import RandomForestClassifier
   ```
2. In `fit()`, instantiate, fit, and store:
   ```python
   self._model = RandomForestClassifier(random_state=self.random_state)
   self._model.fit(X, y)
   return self
   ```
3. In `predict()`, check and delegate:
   ```python
   if self._model is None:
       raise RuntimeError("Call fit() before predict()")
   return self._model.predict(X).astype(int)
   ```

After this, `test_models.py` skipped tests will pass and `experiments/run_ml.py` will produce a full metrics report.

### Phase 4 — `GABasedIDS` (`ids/models/ga_ids.py`)

Before writing any code, decide on the chromosome representation. Consider:

- **Option A (Rule-based):** each gene encodes a condition like `feature_i >= threshold`. An individual is a conjunction of such rules. A connection is flagged if it satisfies the rule set. The fitness function penalises both false negatives and false positives.
- **Option B (Feature selector):** each individual is a binary vector of length 41. The selected features are extracted and passed to a simple classifier (e.g. k-NN or Decision Tree). Fitness is the F1 score on a validation fold.

The DEAP workflow for either option follows the same skeleton:

```python
from deap import base, creator, tools, algorithms

# 1. Define fitness and individual types
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

# 2. Register operators in a Toolbox
toolbox = base.Toolbox()
toolbox.register("attr_gene", ...)          # gene initialiser
toolbox.register("individual", ...)         # individual factory
toolbox.register("population", ...)         # population factory
toolbox.register("evaluate", your_fitness_fn, X=X, y=y)
toolbox.register("mate",   tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=self.mutation_rate)
toolbox.register("select", tools.selTournament, tournsize=self.tournament_size)

# 3. Run evolution
pop = toolbox.population(n=self.population_size)
pop, self.logbook = algorithms.eaSimple(
    pop, toolbox,
    cxpb=self.crossover_rate,
    mutpb=self.mutation_rate,
    ngen=self.n_generations,
    verbose=True,
)

# 4. Store best individual
self._best_individual = tools.selBest(pop, k=1)[0]
```

---

## 10. Running the Project

### Install dependencies

```bash
pip install -r src/requirements.txt
```

### Run the test suite

```bash
pytest src/tests/ -v
```

Expected output before any implementation:

```
37 passed, 6 skipped
```

Expected output after implementing both solvers:

```
43 passed
```

### Run experiments

```bash
# Phase 3 — after implementing MLBasedIDS
python src/experiments/run_ml.py

# Phase 4 — after implementing GABasedIDS
python src/experiments/run_ga.py

# Side-by-side comparison
python src/experiments/compare.py
```

### Run a quick sanity check (data only)

```python
# From the src/ directory
from ids.data.loader import load_nslkdd, preprocess

X_train_raw, y_train = load_nslkdd("train")
X_test_raw,  y_test  = load_nslkdd("test")
X_train, X_test, _   = preprocess(X_train_raw, X_test_raw)

print(X_train.shape)   # (125973, 41)
print(X_test.shape)    # (22544, 41)
print(y_train.value_counts())
```
