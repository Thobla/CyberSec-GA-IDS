"""
GA-based IDS — genetic algorithm detector.

TODO (Phase 4): Implement this class.

Your job
--------
Fill in ``fit`` and ``predict`` below.  The plan.md suggests two chromosome
representations to consider:

  Option A — Rule-based
      Each individual encodes a set of threshold conditions on features.
      A connection is flagged as an attack if it satisfies the rule.

  Option B — Feature selector
      Each individual is a binary mask of length 41 selecting which features
      to pass to a downstream classifier.  Fitness = F1 score of that subset.

Use DEAP for the GA machinery (toolbox, creators, operators).

Suggested hyperparameter stubs are provided in ``__init__`` below — adjust
to taste as you develop the algorithm.
"""

from __future__ import annotations

import numpy as np

from ids.models.base import IDSBase


class GABasedIDS(IDSBase):
    """Genetic algorithm intrusion detector.

    Parameters
    ----------
    population_size : int
        Number of individuals per generation.
    n_generations : int
        Maximum number of generations to run.
    crossover_rate : float
        Probability of crossover between two individuals (cx_pb in DEAP).
    mutation_rate : float
        Per-gene probability of mutation (mut_pb / ind_pb in DEAP).
    tournament_size : int
        Number of individuals competing in each tournament selection.
    random_state : int
        Seed for the DEAP random number generator.

    Example
    -------
    >>> model = GABasedIDS(population_size=200, n_generations=50)
    >>> model.fit(X_train, y_train)
    >>> predictions = model.predict(X_test)
    """

    name = "GA-based IDS"

    def __init__(
        self,
        population_size: int = 100,
        n_generations: int = 50,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        tournament_size: int = 3,
        random_state: int = 42,
    ) -> None:
        self.population_size = population_size
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.random_state = random_state

        self._best_individual = None  # set during fit()
        self.logbook = None           # store DEAP logbook for convergence plots

    # ── TODO: implement fit ───────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GABasedIDS":
        """Evolve the GA on training data.

        Hints
        -----
        1. Set up DEAP creator (FitnessMax / Individual).
        2. Register operators in a Toolbox (mate, mutate, select, evaluate).
        3. Define your fitness function — a good start is weighted F1 or
           (detection_rate - alpha * false_positive_rate).
        4. Run the main GA loop (e.g. algorithms.eaSimple or a custom loop).
        5. Store the best individual as ``self._best_individual``.
        6. Store the DEAP logbook as ``self.logbook`` for plotting later.
        7. Return ``self``.
        """
        raise NotImplementedError(
            "GABasedIDS.fit() is not implemented yet. "
            "This is your task for Phase 4."
        )

    # ── TODO: implement predict ───────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Apply the best evolved individual to classify X.

        Hints
        -----
        - Check ``self._best_individual`` is not None.
        - Decode the individual (threshold rules or feature mask) and
          return binary predictions as a numpy array of ints.
        """
        raise NotImplementedError(
            "GABasedIDS.predict() is not implemented yet. "
            "This is your task for Phase 4."
        )

    # ── Optional helper ───────────────────────────────────────────────────────

    def convergence_curve(self) -> list[float]:
        """Return per-generation best fitness values (from ``self.logbook``).

        Useful for plotting.  Implement once you have a logbook.
        """
        raise NotImplementedError(
            "convergence_curve() is not implemented yet. "
            "Implement after fit() is working."
        )
