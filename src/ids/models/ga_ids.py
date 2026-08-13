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

import json

from copy import deepcopy

from dataclasses import dataclass

import random as rand

from pathlib import Path

from abc import ABC, abstractmethod

from typing import Generic, TypeVar, Any

from .base import IDSBase

from ..evaluation.metrics import recall, false_positive_rate

T = TypeVar("T", tuple[int, int], tuple[float, float], str)
G = TypeVar("G", bound="BaseGene[Any, Any]")


class DataHandler:
    map_index_to_feature_name = dict()
    map_index_to_type = dict()
    map_index_to_range = dict()
    map_index_to_allowed_values = dict()

    def __init__(self):
        self.data_list = []
        schema_path = Path(__file__).parent / "gene_schema.json"
        with open(schema_path, "r") as raw:
            self.data_list: list[dict[Any, Any]] = json.load(raw)["features"]
        for i in range(len(self.data_list)):
            self.map_index_to_feature_name[i] = self.data_list[i]["name"]
            self.map_index_to_type[i] = self.data_list[i]["type"]
            self.map_index_to_range[i] = self.data_list[i]["ranges"]
            self.map_index_to_allowed_values[i] = self.data_list[i][
                "allowed_values"
            ]


class Individual:
    def __init__(
        self,
        data_handler: DataHandler,
        included_features: list[int],
        excluded_features: list[int],
        gene_factory: GeneFactoryManagerHandlerWorkshop,
        random: rand.Random,
        encoding: list[BaseGene] = [],
    ):
        self.data_handler = data_handler
        self.included_features = included_features.copy()
        self.excluded_features = excluded_features.copy()
        self.gene_factory = gene_factory
        self.random = random
        self._fitness: float | None = None  # cached by GAContainer.compute_fitness
        if len(encoding) == 0:
            self.encoding = self.initialize()
        else:
            self.encoding = encoding

    def initialize(self) -> list[BaseGene]:
        encoding = []
        for index in self.included_features:
            encoding.append(self.gene_factory.construct_new_gene(index))
        self.encoding = encoding
        return encoding

    def add_random_feature(self):
        if not self.excluded_features:
            return  # nothing left to add
        index: int = self.excluded_features.pop(
            self.random.randint(0, len(self.excluded_features) - 1)
        )
        self.included_features.append(index)
        self.encoding.append(self.gene_factory.construct_new_gene(index))
        self._fitness = None  # invalidate: encoding changed

    def remove_random_feature(self):
        if not self.included_features:
            return  # nothing left to remove
        index: int = self.included_features.pop(
            self.random.randint(0, len(self.included_features) - 1)
        )
        self.excluded_features.append(index)
        self.encoding.remove(
            next((gene for gene in self.encoding if gene.index == index))
        )
        self._fitness = None  # invalidate: encoding changed

    def get_gene(self, feature_index) -> BaseGene:
        for gene in self.encoding:
            if feature_index == gene.index:
                return gene
        raise Exception("Gene not found")

    def classify_row(self, row) -> bool:
        """Return True (attack) if *row* satisfies every included-feature
        condition (conjunction of this individual's genes).

        An individual with no included features (empty encoding) predicts
        "normal" rather than "attack" — without this guard, ``all([])``
        would vacuously evaluate to True and every empty-rule individual
        would flag all traffic as an attack.
        """
        if not self.encoding:
            return False
        return all(gene.compare_feature(row[gene.index]) for gene in self.encoding)

    def predict(self, X) -> np.ndarray:
        """Vectorized binary predictions (0=normal, 1=attack) for a 2D X."""
        return np.array([int(self.classify_row(row)) for row in X], dtype=int)


class FitnessEvaluator:
    """Scores an :class:`Individual` against a fixed (X, y) training set.

    Kept separate from :class:`GAContainer` (strategy pattern) so the
    fitness formula can be swapped/tuned/unit-tested independently of the
    evolution loop.

    fitness = detection_rate (recall) - alpha * false_positive_rate
              - complexity_penalty * (n_included_features / n_total_features)

    Parameters
    ----------
    X, y : training data. **Must be the raw (unscaled, unencoded) feature
        matrix** — the same units as ``gene_schema.json`` (e.g. raw
        ``duration`` in seconds, ``service`` as the literal string
        ``"http"``). Passing the MinMax-scaled / label-encoded output of
        ``ids.data.loader.preprocess()`` will silently break fitness: every
        RangeGene/RateGene threshold would be defined in raw units while
        the data lives in [0, 1], and CategoryGene string comparisons
        would never match label-encoded integers.
    alpha : float
        Weight applied to the false-positive-rate penalty.
    complexity_penalty : float
        Optional weight discouraging rules with many included features
        (parsimony / overfitting control). 0.0 disables it.
    n_total_features : int
        Total number of features available (for normalising the
        complexity penalty). Defaults to the full NSL-KDD feature count.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        alpha: float = 0.3,
        complexity_penalty: float = 0.0,
        n_total_features: int = 41,
    ):
        self.X = X
        self.y = y
        self.alpha = alpha
        self.complexity_penalty = complexity_penalty
        self.n_total_features = n_total_features

    def evaluate(self, individual: Individual) -> float:
        y_pred = individual.predict(self.X)
        detection_rate = recall(self.y, y_pred)
        fpr = false_positive_rate(self.y, y_pred)
        score = detection_rate - self.alpha * fpr
        if self.complexity_penalty:
            score -= self.complexity_penalty * (
                len(individual.included_features) / self.n_total_features
            )
        return score


class GAContainer:
    def __init__(
        self,
        population_size: int = 50,
        max_gen=50,
        mutations_per_gen: int = 100,
        crossovers_per_gen: int = 20,
        feat_initial_inclution_rate: float = 0.5,
        mutation_inclution_rate: float = 0.2,
        mutation_exclution_rate: float = 0.3,
    ):
        self.random: rand.Random = rand.Random()
        self.data_handler: DataHandler = DataHandler()
        self.geneSwissArmyKnife: GeneFactoryManagerHandlerWorkshop = (
            GeneFactoryManagerHandlerWorkshop(self.data_handler, self.random)
        )
        self.population_size: int = population_size
        self.population: list[Individual] = []
        self.new_population: list[Individual] = []
        self.mutations_per_gen: int = mutations_per_gen
        self.crossovers_per_gen: int = crossovers_per_gen
        self.feat_initial_inclution_rate: float = feat_initial_inclution_rate
        self.mutation_inclution_rate: float = mutation_inclution_rate
        self.mutation_exclution_rate: float = mutation_exclution_rate
        self.current_gen: int = 0
        self.max_gen: int = max_gen
        self.fitness_evaluator: FitnessEvaluator | None = None
        self.best_fitness_per_gen: list[float] = []  # convergence log

    def set_training_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        alpha: float = 0.3,
        complexity_penalty: float = 0.0,
    ) -> None:
        """Attach the (raw-unit) training data fitness will be scored against.

        Must be called before ``evolve()``. See ``FitnessEvaluator`` for the
        raw-vs-preprocessed data requirement.
        """
        self.fitness_evaluator = FitnessEvaluator(
            X,
            y,
            alpha=alpha,
            complexity_penalty=complexity_penalty,
            n_total_features=len(self.data_handler.data_list),
        )

    def evolve(self):
        if self.fitness_evaluator is None:
            raise RuntimeError(
                "GAContainer.set_training_data(X, y) must be called before evolve()."
            )
        while self.current_gen < self.max_gen:
            for _ in range(self.mutations_per_gen):
                self.population.append(self.mutate())

            for _ in range(self.crossovers_per_gen):
                self.population.append(self.crossover())

            self.prune_population()
            # population[0] is best-first after prune_population's sort.
            self.best_fitness_per_gen.append(self.compute_fitness(self.population[0]))
            self.current_gen += 1

    def mutate(self) -> Individual:
        rand_value: float = self.random.random()
        mom: Individual = self.population[
            self.random.randint(0, self.population_size - 1)
        ]
        # NOTE: must deep-copy the encoding (and the included/excluded lists),
        # otherwise `child` shares the same list and BaseGene objects as
        # `mom`. Mutating the child in-place (e.g. `gene.gene = ...` below)
        # would then silently corrupt the parent individual too.
        child: Individual = Individual(
            mom.data_handler,
            mom.included_features,
            mom.excluded_features,
            mom.gene_factory,
            mom.random,
            deepcopy(mom.encoding),
        )
        if rand_value <= self.mutation_inclution_rate:
            child.add_random_feature()
        elif rand_value <= self.mutation_inclution_rate + self.mutation_exclution_rate:
            child.remove_random_feature()
        else:
            gene: BaseGene = self.random.choice(child.encoding)
            gene.gene = gene.generate_gene()  # We randomize the gene
            child._fitness = None  # invalidate: gene threshold changed
        return child

    def crossover(self) -> Individual:
        mom_1_index: int = self.random.randint(0, self.population_size - 1)
        while (
            mom_2_index := self.random.randint(0, self.population_size - 1)
        ) == mom_1_index:
            pass
        mom_1: Individual = self.population[mom_1_index]
        mom_2: Individual = self.population[mom_2_index]
        child = Individual(
            data_handler=self.data_handler,
            included_features=[],
            excluded_features=[],
            gene_factory=self.geneSwissArmyKnife,
            random=self.random,
            encoding=[],
        )
        for included in mom_1.included_features:
            if included in mom_2.included_features:
                child.included_features.append(included)
                if self.random.random() <= 0.5:
                    child.encoding.append(deepcopy(mom_1.get_gene(included)))
                else:
                    child.encoding.append(deepcopy(mom_2.get_gene(included)))
            else:
                if self.random.random() <= 0.5:
                    child.included_features.append(included)
                    child.encoding.append(deepcopy(mom_1.get_gene(included)))
                else:
                    child.excluded_features.append(included)
        for excluded in mom_1.excluded_features:
            if excluded in mom_2.included_features:
                if self.random.random() <= 0.5:
                    child.excluded_features.append(excluded)
                else:
                    child.included_features.append(excluded)
                    child.encoding.append(deepcopy(mom_2.get_gene(excluded)))
            else:
                child.excluded_features.append(excluded)
        return child

    def prune_population(self):
        # Sort best-first (higher fitness = better) and truncate back down to
        # population_size, otherwise the population grows unbounded every
        # generation since mutate()/crossover() only ever append.
        self.population.sort(key=self.compute_fitness, reverse=True)
        self.population = self.population[: self.population_size]

    def compute_fitness(self, individual: Individual) -> float:
        """Fitness of *individual*, memoized on the instance.

        Survivors carry over the same ``Individual`` object across
        generations (``prune_population`` only slices, it never copies), so
        caching here avoids re-scoring unchanged individuals every
        generation. The cache is invalidated automatically whenever the
        individual's encoding is mutated (see ``Individual.add_random_feature``,
        ``Individual.remove_random_feature``, and the direct-gene-mutation
        branch in ``mutate()``).
        """
        if individual._fitness is None:
            individual._fitness = self.fitness_evaluator.evaluate(individual)
        return individual._fitness

    def initialize_population(self) -> None:
        for _ in range(self.population_size):
            feature_lists: tuple[list[int], list[int]] = (
                self.generate_random_feature_lists()
            )
            feature_inclution_list: list[int] = feature_lists[0]
            feature_exclution_list: list[int] = feature_lists[1]
            self.population.append(
                Individual(
                    data_handler=self.data_handler,
                    included_features=feature_inclution_list,
                    excluded_features=feature_exclution_list,
                    gene_factory=self.geneSwissArmyKnife,
                    random=self.random,
                )
            )

    def generate_random_feature_lists(self) -> tuple[list[int], list[int]]:
        feature_inclution_list: list[int] = []
        feature_exclution_list: list[int] = []
        for i in range(len(self.data_handler.data_list)):
            if self.random.random() <= self.feat_initial_inclution_rate:
                feature_inclution_list.append(i)
            else:
                feature_exclution_list.append(i)

        return (feature_inclution_list, feature_exclution_list)


class GeneFactoryManagerHandlerWorkshop:
    def __init__(self, data_handler: DataHandler, random: rand.Random):
        self.data_handler = data_handler
        self.random = random

    def construct_new_gene(self, index: int) -> BaseGene:
        match self.data_handler.map_index_to_type[index]:
            case "range":
                return RangeGene(self.data_handler, index, self.random)
            case "rate":
                return RateGene(self.data_handler, index, self.random)
            case "category":
                return CategoryGene(self.data_handler, index, self.random)
        raise Exception("undefined feature type")

    def generate_new_gene(self, gene: BaseGene) -> BaseGene:
        type: str = self.data_handler.map_index_to_type[gene.index]
        match type:
            case "range":
                return RangeGene(self.data_handler, gene.index, self.random)
            case "rate":
                return RateGene(self.data_handler, gene.index, self.random)
            case "category":
                return CategoryGene(self.data_handler, gene.index, self.random)
        raise Exception("unknown type in mutation of gene")

    def copy_existing_gene(self, mom: BaseGene):
        type: str = self.data_handler.map_index_to_type[mom.index]
        match type:
            case "range":
                return RangeGene(
                    self.data_handler, mom.index, self.random, gene=mom.gene.deepcopy()
                )
            case "rate":
                return RateGene(
                    self.data_handler, mom.index, self.random, gene=mom.gene.deepcopy()
                )
            case "category":
                return CategoryGene(
                    self.data_handler, mom.index, self.random, gene=mom.gene.deepcopy()
                )


class BaseGene(ABC, Generic[T, G]):
    def __init__(
        self,
        data_handler: DataHandler,
        index: int,
        random: rand.Random,
        gene: T | None = None,
    ):
        self.random = random
        self.data_handler: DataHandler = data_handler
        self.index: int = index
        self.ranges: list[int] = data_handler.map_index_to_range[index]
        self.allowed_values = data_handler.map_index_to_allowed_values[index]
        self.gene: T = self.generate_gene() if gene is None else gene
        self.validate()

    @abstractmethod
    def generate_gene(self) -> T: ...

    @abstractmethod
    def validate(self) -> bool: ...

    @abstractmethod
    def compare_feature(self, feature_value) -> bool: ...


class RangeGene(BaseGene[tuple[int, int], "RangeGene"]):
    def __init__(
        self,
        data_handler: DataHandler,
        index: int,
        random: rand.Random,
        gene: tuple[int, int] | None = None,
    ):
        super().__init__(data_handler, index, random, gene=gene)

    def generate_gene(self) -> tuple[int, int]:
        int_a = self.random.randint(self.ranges[0], self.ranges[1])
        int_b = self.random.randint(int_a, self.ranges[1])
        return (int_a, int_b)

    def validate(self) -> bool:
        return (
            self.gene[0] <= self.gene[1]
            and self.ranges[0] <= self.ranges[1]
            and self.ranges[0] <= self.gene[0]
            and self.gene[1] <= self.ranges[1]
        )

    def compare_feature(self, feature_value) -> bool:
        return self.gene[0] <= feature_value and feature_value <= self.gene[1]


class RateGene(
    BaseGene[tuple[float, float], "RateGene"]
):  # TODO: Can remove class and move functionality into rangeGene
    def __init__(
        self,
        data_handler: DataHandler,
        index: int,
        random: rand.Random,
        gene: tuple[float, float] | None = None,
    ):
        super().__init__(data_handler, index, random, gene=gene)

    def generate_gene(self) -> tuple[float, float]:
        float_a = self.random.uniform(self.ranges[0], self.ranges[1])
        float_b = self.random.uniform(float_a, self.ranges[1])
        return (float_a, float_b)

    def validate(self) -> bool:
        return (
            self.gene[0] <= self.gene[1]
            and self.ranges[0] <= self.ranges[1]
            and self.ranges[0] <= self.gene[0]
            and self.gene[1] <= self.ranges[1]
        )

    def compare_feature(self, feature_value) -> bool:
        return self.gene[0] <= feature_value and feature_value <= self.gene[1]


class CategoryGene(BaseGene[str, "CategoryGene"]):
    def __init__(
        self,
        data_handler: DataHandler,
        index: int,
        random: rand.Random,
        gene: str | None = None,
    ):
        super().__init__(data_handler, index, random, gene=gene)

    def generate_gene(self) -> str:
        return self.allowed_values[self.random.randint(0, len(self.allowed_values) - 1)]

    def validate(self) -> bool:
        return self.gene and self.gene in self.allowed_values

    def compare_feature(self, feature_value) -> bool:
        return feature_value == self.gene


@dataclass(frozen=True)
class GAHyperparameters:
    """Bundles the GA/fitness knobs shared by every single-rule GA run.

    Both ``GABasedIDS`` (one rule) and ``SequentialCoveringGAIDS`` (a rule
    set built by repeated single-rule runs) configure their per-round
    ``GAContainer`` identically via this object and ``_evolve_rule`` — this
    keeps the "how do I evolve one rule" logic in exactly one place.
    """

    population_size: int = 100
    n_generations: int = 50
    mutations_per_gen: int = 100
    crossovers_per_gen: int = 20
    feat_initial_inclusion_rate: float = 0.5
    mutation_inclusion_rate: float = 0.2
    mutation_exclusion_rate: float = 0.3
    fitness_alpha: float = 0.3
    fitness_complexity_penalty: float = 0.0


def _evolve_rule(
    X: np.ndarray,
    y: np.ndarray,
    hyperparams: GAHyperparameters,
    seed: int,
) -> tuple[Individual, float, list[float]]:
    """Run one GA evolution and return its best rule (single signature).

    X must be the raw (unscaled, unencoded) feature matrix — see
    ``FitnessEvaluator`` docstring for why. Categorical columns must still
    contain their original string values (e.g. ``"tcp"``).

    Returns
    -------
    (best_individual, best_fitness, best_fitness_per_gen)
    """
    container = GAContainer(
        population_size=hyperparams.population_size,
        max_gen=hyperparams.n_generations,
        mutations_per_gen=hyperparams.mutations_per_gen,
        crossovers_per_gen=hyperparams.crossovers_per_gen,
        feat_initial_inclution_rate=hyperparams.feat_initial_inclusion_rate,
        mutation_inclution_rate=hyperparams.mutation_inclusion_rate,
        mutation_exclution_rate=hyperparams.mutation_exclusion_rate,
    )
    container.random.seed(seed)
    container.set_training_data(
        X,
        y,
        alpha=hyperparams.fitness_alpha,
        complexity_penalty=hyperparams.fitness_complexity_penalty,
    )
    container.initialize_population()
    container.evolve()

    best = max(container.population, key=container.compute_fitness)
    best_fitness = container.compute_fitness(best)
    return best, best_fitness, container.best_fitness_per_gen


class GABasedIDS(IDSBase):
    """Genetic algorithm intrusion detector.

    Chromosome representation: each individual is a variable-length
    conjunction of threshold/category conditions (one gene per included
    feature — see ``Individual``/``BaseGene``). A connection is flagged as
    an attack if it satisfies every included-feature condition.

    Selection/replacement is elitist truncation, not tournament selection:
    each generation, ``mutations_per_gen`` mutated children and
    ``crossovers_per_gen`` crossed-over children are appended to the
    population, then ``prune_population()`` sorts by fitness (descending)
    and truncates back down to ``population_size``.

    Parameters
    ----------
    population_size : int
        Number of individuals kept after each generation's pruning step.
    n_generations : int
        Number of generations to run.
    mutations_per_gen : int
        Number of mutated children produced each generation.
    crossovers_per_gen : int
        Number of crossed-over children produced each generation.
    feat_initial_inclusion_rate : float
        Probability that a given feature is included when randomly
        initializing the starting population.
    mutation_inclusion_rate : float
        Probability that a mutation event adds a random currently-excluded
        feature (vs. removing a feature or randomizing an existing gene).
    mutation_exclusion_rate : float
        Probability that a mutation event removes a random currently-
        included feature. The remaining probability mass
        (``1 - mutation_inclusion_rate - mutation_exclusion_rate``)
        randomizes one existing gene's threshold/category in place.
    fitness_alpha : float
        Weight on the false-positive-rate penalty in the fitness function
        (see ``FitnessEvaluator``).
    fitness_complexity_penalty : float
        Optional weight discouraging rules with many included features.
        0.0 disables it.
    random_state : int
        Seed for the internal ``random.Random`` instance.

    Example
    -------
    >>> model = GABasedIDS(population_size=200, n_generations=50)
    >>> model.fit(X_train, y_train)  # X_train must be RAW (unscaled) features
    >>> predictions = model.predict(X_test)
    """

    name = "GA-based IDS"

    def __init__(
        self,
        population_size: int = 100,
        n_generations: int = 50,
        mutations_per_gen: int = 100,
        crossovers_per_gen: int = 20,
        feat_initial_inclusion_rate: float = 0.5,
        mutation_inclusion_rate: float = 0.2,
        mutation_exclusion_rate: float = 0.3,
        fitness_alpha: float = 0.3,
        fitness_complexity_penalty: float = 0.0,
        random_state: int = 0,
    ) -> None:
        self.population_size = population_size
        self.n_generations = n_generations
        self.mutations_per_gen = mutations_per_gen
        self.crossovers_per_gen = crossovers_per_gen
        self.feat_initial_inclusion_rate = feat_initial_inclusion_rate
        self.mutation_inclusion_rate = mutation_inclusion_rate
        self.mutation_exclusion_rate = mutation_exclusion_rate
        self.fitness_alpha = fitness_alpha
        self.fitness_complexity_penalty = fitness_complexity_penalty
        self.random_state = random_state

        self._best_individual: Individual | None = None  # set during fit()
        self.logbook: list[float] | None = None  # best fitness per generation

    def _hyperparams(self) -> "GAHyperparameters":
        return GAHyperparameters(
            population_size=self.population_size,
            n_generations=self.n_generations,
            mutations_per_gen=self.mutations_per_gen,
            crossovers_per_gen=self.crossovers_per_gen,
            feat_initial_inclusion_rate=self.feat_initial_inclusion_rate,
            mutation_inclusion_rate=self.mutation_inclusion_rate,
            mutation_exclusion_rate=self.mutation_exclusion_rate,
            fitness_alpha=self.fitness_alpha,
            fitness_complexity_penalty=self.fitness_complexity_penalty,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GABasedIDS":
        """Evolve a single rule (one signature) on training data.

        X must be the raw (unscaled, unencoded) feature matrix — see
        ``FitnessEvaluator`` docstring for why. Categorical columns must
        still contain their original string values (e.g. ``"tcp"``).
        """
        self._best_individual, _fitness, self.logbook = _evolve_rule(
            X, y, self._hyperparams(), seed=self.random_state
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Apply the best evolved individual to classify X (raw units, see fit())."""
        if self._best_individual is None:
            raise RuntimeError("Call fit() before predict()")
        return self._best_individual.predict(X)

    def convergence_curve(self) -> list[float]:
        """Return per-generation best fitness values recorded during fit()."""
        if self.logbook is None:
            raise RuntimeError("Call fit() before convergence_curve()")
        return self.logbook


class SequentialCoveringGAIDS(IDSBase):
    """GA-based IDS that evolves a *set* of rules via sequential covering.

    ``GABasedIDS`` only ever keeps a single evolved rule (signature), so the
    final detector can only recognise attacks that look like that one rule
    (empirically ``logged_in == 0`` on NSL-KDD). This class instead runs the
    separate-and-conquer / sequential-covering strategy used by classic
    rule-based GA-IDS literature:

    1. Evolve a rule on the full training set.
    2. Remove the attack rows that rule *correctly* flags from further
       consideration (they are already "covered" and don't need a new
       rule). Normal rows are **never** removed — every future rule is
       still scored against the full set of normal traffic, so later,
       more specialised rules are not rewarded for ignoring false
       positives on connections earlier rules already handled correctly.
    3. Evolve a new rule on the remaining (uncovered attacks + all
       normals) data, targeting whatever attack types the first rule
       missed (e.g. a less common attack category).
    4. Repeat until ``max_rules`` is reached, no attack rows remain
       uncovered, or a candidate rule fails to *improve the whole rule
       set's* fitness on the FULL data (see below), guaranteeing
       termination and preventing useless/harmful rules from being kept.

    At prediction time, a connection is flagged as an attack if it
    matches **any** rule in the learned rule set (logical OR).

    Why a per-round "new coverage" check is not enough
    ----------------------------------------------------
    A naive acceptance rule ("keep the candidate rule if it correctly
    flags at least one previously-uncovered attack row") is unsound here:
    once round 1 uses a binary feature such as ``logged_in == 0`` to
    cover its rules, *every remaining attack row trivially has
    ``logged_in == 1``* (otherwise round 1 would already have covered
    it). The GA can then "discover" ``logged_in == 1`` as a
    round-2 rule — it perfectly covers 100% of the remaining attacks by
    construction, yet it is really just the logical complement of round
    1's condition, and ORing it in makes the two rules jointly match
    almost every connection (empirically confirmed: round-1/round-2 rule
    predictions on NSL-KDD overlapped on 0 rows and covered all but 13 of
    25,192 rows — i.e. the ensemble degenerated into "always predict
    attack", collapsing FPR to ~100%).

    To prevent this, a candidate rule is only accepted if adding it to
    the rule set actually **improves the ensemble's own
    detection_rate - alpha * fpr score on the full dataset**
    (by more than ``min_fitness_gain``) — not just its own isolated,
    round-local fitness. This directly penalises the FPR blow-up above
    and rejects rules that are only "useful" because they were evaluated
    on a training subset that no longer contains the connections they'd
    misclassify.

    Parameters
    ----------
    max_rules : int
        Maximum number of rules (signatures) to extract.
    min_fitness_gain : float
        Minimum increase in the *ensemble's* full-dataset fitness
        (``detection_rate - fitness_alpha * fpr``) a candidate rule must
        provide to be accepted into the rule set. Guards against
        accepting rules that duplicate earlier signatures, add no new
        true positives, or (as above) only look good on the shrinking
        per-round training subset while hurting overall FPR.
    (all other parameters mirror ``GABasedIDS`` and configure every
    per-rule GA run identically)

    Example
    -------
    >>> model = SequentialCoveringGAIDS(max_rules=5)
    >>> model.fit(X_train, y_train)  # X_train must be RAW (unscaled) features
    >>> predictions = model.predict(X_test)
    >>> model.rules_  # evolved Individual objects, one per signature
    """

    name = "GA Sequential-Covering IDS"

    def __init__(
        self,
        max_rules: int = 5,
        min_fitness_gain: float = 0.01,
        population_size: int = 100,
        n_generations: int = 50,
        mutations_per_gen: int = 100,
        crossovers_per_gen: int = 20,
        feat_initial_inclusion_rate: float = 0.15,
        mutation_inclusion_rate: float = 0.2,
        mutation_exclusion_rate: float = 0.3,
        fitness_alpha: float = 0.3,
        fitness_complexity_penalty: float = 0.0,
        random_state: int = 0,
    ) -> None:
        self.max_rules = max_rules
        self.min_fitness_gain = min_fitness_gain
        self.population_size = population_size
        self.n_generations = n_generations
        self.mutations_per_gen = mutations_per_gen
        self.crossovers_per_gen = crossovers_per_gen
        self.feat_initial_inclusion_rate = feat_initial_inclusion_rate
        self.mutation_inclusion_rate = mutation_inclusion_rate
        self.mutation_exclusion_rate = mutation_exclusion_rate
        self.fitness_alpha = fitness_alpha
        self.fitness_complexity_penalty = fitness_complexity_penalty
        self.random_state = random_state

        self.rules_: list[Individual] = []  # one per accepted signature
        self.rule_fitness_: list[float] = []  # rule's own-round fitness
        self.ensemble_fitness_: list[float] = []  # full-set score after each accepted rule
        self.logbooks_: list[list[float]] = []  # per-rule convergence curves

    def _hyperparams(self) -> "GAHyperparameters":
        return GAHyperparameters(
            population_size=self.population_size,
            n_generations=self.n_generations,
            mutations_per_gen=self.mutations_per_gen,
            crossovers_per_gen=self.crossovers_per_gen,
            feat_initial_inclusion_rate=self.feat_initial_inclusion_rate,
            mutation_inclusion_rate=self.mutation_inclusion_rate,
            mutation_exclusion_rate=self.mutation_exclusion_rate,
            fitness_alpha=self.fitness_alpha,
            fitness_complexity_penalty=self.fitness_complexity_penalty,
        )

    def _ensemble_score(self, preds: np.ndarray, y: np.ndarray) -> float:
        """detection_rate - fitness_alpha * fpr of the whole rule set so far."""
        return recall(y, preds) - self.fitness_alpha * false_positive_rate(y, preds)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SequentialCoveringGAIDS":
        """Extract a rule set via sequential covering.

        X must be the raw (unscaled, unencoded) feature matrix, same
        contract as ``GABasedIDS.fit``.
        """
        y = np.asarray(y)
        hyperparams = self._hyperparams()
        self.rules_ = []
        self.rule_fitness_ = []
        self.ensemble_fitness_ = []
        self.logbooks_ = []

        covered = np.zeros(len(y), dtype=bool)  # attack rows already explained
        ensemble_preds = np.zeros(len(y), dtype=int)
        ensemble_score = self._ensemble_score(ensemble_preds, y)  # 0.0 for empty rule set

        for round_idx in range(self.max_rules):
            uncovered = ~covered  # keeps all normals + not-yet-covered attacks
            if not np.any(y[uncovered] == 1):
                break  # every attack row is already covered

            rule, fitness, logbook = _evolve_rule(
                X[uncovered],
                y[uncovered],
                hyperparams,
                seed=self.random_state + round_idx,
            )

            rule_preds = rule.predict(X)
            candidate_preds = ensemble_preds | rule_preds
            candidate_score = self._ensemble_score(candidate_preds, y)

            if candidate_score - ensemble_score < self.min_fitness_gain:
                # Candidate does not improve the FULL rule set's own
                # detection/FPR trade-off enough to be worth keeping —
                # see class docstring for why a round-local coverage
                # check alone is not a sufficient acceptance criterion.
                break

            self.rules_.append(rule)
            self.rule_fitness_.append(fitness)
            self.ensemble_fitness_.append(candidate_score)
            self.logbooks_.append(logbook)

            covered |= (rule_preds == 1) & (y == 1)
            ensemble_preds = candidate_preds
            ensemble_score = candidate_score

        if not self.rules_:
            raise RuntimeError(
                "Sequential covering failed to evolve any usable rule. "
                "Try increasing n_generations/population_size or lowering "
                "min_fitness_gain."
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Flag a connection as an attack if it matches ANY learned rule."""
        if not self.rules_:
            raise RuntimeError("Call fit() before predict()")
        preds = np.zeros(len(X), dtype=int)
        for rule in self.rules_:
            preds = preds | rule.predict(X)
        return preds

    def convergence_curve(self) -> list[list[float]]:
        """Return each rule's per-generation best-fitness curve, in order."""
        if not self.logbooks_:
            raise RuntimeError("Call fit() before convergence_curve()")
        return self.logbooks_
