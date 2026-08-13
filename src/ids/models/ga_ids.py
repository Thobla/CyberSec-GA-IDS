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

from copy import deepcopy

from dataclasses import dataclass

import random as rand

from pathlib import Path

from abc import ABC, abstractmethod

from typing import Generic, TypeVar, Any

from .base import IDSBase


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
