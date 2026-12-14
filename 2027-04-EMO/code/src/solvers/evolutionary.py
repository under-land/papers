from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from src.experiment import OptimizationStep, RunContext, RunResult, to_jsonable

from .base import Optimizer


@dataclass
class Individual:
    genome: Any
    fitness: float | None = None
    age: int = 0

    def clone(self) -> "Individual":
        return Individual(copy_genome(self.genome), self.fitness, self.age)


SelectionMethod = Callable[
    [list[Individual], int, bool, np.random.Generator, dict[str, Any]],
    list[Individual],
]


@dataclass
class EvolutionaryOptimizer(Optimizer):
    name: str = "evolutionary"
    population_size: int = 30
    mutation_rate: float = 0.3
    recombination_rate: float = 0.3
    hypermutation_rate: float = 0.1
    mutation_strength: float = 0.1
    selection_method: str = "cutoff"
    parent_selection_method: str = "tournament"
    tournament_size: int = 3
    grace_period: int = 5
    walk_rate: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)

    def run(
        self,
        problem: Any,
        context: RunContext,
        max_iterations: int,
    ) -> RunResult:
        if self.population_size <= 0:
            raise ValueError("population_size must be positive.")

        population = [
            Individual(problem.sample_solution(context.rng))
            for _ in range(self.population_size)
        ]
        evaluation_count = evaluate_missing(population, problem)
        population = self.select_survivors(population, problem.minimize, context.rng)
        steps: list[OptimizationStep] = [
            OptimizationStep(
                iteration=0,
                evaluation_count=evaluation_count,
                current_solutions=[copy_genome(individual.genome) for individual in population],
            )
        ]

        for generation in range(1, max_iterations):
            for individual in population:
                individual.age += 1

            expanded = [individual.clone() for individual in population]

            for individual in population:
                if context.rng.random() < self.recombination_rate:
                    mate = self.select_parent(population, problem.minimize, context.rng)
                    expanded.append(
                        Individual(
                            recombine_genomes(
                                individual.genome,
                                mate.genome,
                                context.rng,
                                problem,
                            )
                        )
                    )

            for individual in population:
                if context.rng.random() < self.mutation_rate:
                    expanded.append(
                        Individual(
                            mutate_genome(
                                individual.genome,
                                context.rng,
                                problem,
                                self.mutation_strength,
                            )
                        )
                    )

            hypermutant_count = int(round(self.hypermutation_rate * self.population_size))
            for _ in range(hypermutant_count):
                expanded.append(Individual(problem.sample_solution(context.rng)))

            evaluation_count += evaluate_missing(expanded, problem)
            population = self.select_survivors(expanded, problem.minimize, context.rng)
            steps.append(
                OptimizationStep(
                    iteration=generation,
                    evaluation_count=evaluation_count,
                    current_solutions=[
                        copy_genome(individual.genome) for individual in population
                    ],
                )
            )

        return RunResult(
            steps=steps,
            metadata={
                "optimizer": self.name,
                "population_size": self.population_size,
                "mutation_rate": self.mutation_rate,
                "recombination_rate": self.recombination_rate,
                "hypermutation_rate": self.hypermutation_rate,
                "mutation_strength": self.mutation_strength,
                "selection_method": self.selection_method,
                "parent_selection_method": self.parent_selection_method,
                "tournament_size": self.tournament_size,
                "evaluations": evaluation_count,
            },
        )

    def select_survivors(
        self,
        population: list[Individual],
        minimize: bool,
        rng: np.random.Generator,
    ) -> list[Individual]:
        method = SELECTION_METHODS[self.selection_method]
        return method(population, self.population_size, minimize, rng, self.selection_args())

    def select_parent(
        self,
        population: list[Individual],
        minimize: bool,
        rng: np.random.Generator,
    ) -> Individual:
        method = PARENT_SELECTION_METHODS[self.parent_selection_method]
        return method(population, 1, minimize, rng, self.selection_args())[0]

    def selection_args(self) -> dict[str, Any]:
        return {
            "tournament_size": self.tournament_size,
            "grace_period": self.grace_period,
            "walk_rate": self.walk_rate,
        }

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data.update(
            to_jsonable(
                {
                    "population_size": self.population_size,
                    "mutation_rate": self.mutation_rate,
                    "recombination_rate": self.recombination_rate,
                    "hypermutation_rate": self.hypermutation_rate,
                    "mutation_strength": self.mutation_strength,
                    "selection_method": self.selection_method,
                    "parent_selection_method": self.parent_selection_method,
                    "tournament_size": self.tournament_size,
                    "grace_period": self.grace_period,
                    "walk_rate": self.walk_rate,
                }
            )
        )
        return data


def evaluate_missing(population: list[Individual], problem: Any) -> int:
    evaluations = 0
    for individual in population:
        if individual.fitness is None:
            individual.fitness = float(problem.evaluate(individual.genome))
            evaluations += 1
    return evaluations


def sorted_by_fitness(population: list[Individual], minimize: bool) -> list[Individual]:
    return sorted(population, key=lambda individual: individual.fitness, reverse=not minimize)


def select_by_cutoff(
    population: list[Individual],
    size: int,
    minimize: bool,
    rng: np.random.Generator,
    args: dict[str, Any],
) -> list[Individual]:
    return sorted_by_fitness(population, minimize)[:size]


def select_by_graceful_cutoff(
    population: list[Individual],
    size: int,
    minimize: bool,
    rng: np.random.Generator,
    args: dict[str, Any],
) -> list[Individual]:
    grace_period = args["grace_period"]
    young = [
        individual
        for individual in population
        if individual.age >= 1 and individual.age <= grace_period
    ]
    young_ids = {id(individual) for individual in young}
    rest = [individual for individual in population if id(individual) not in young_ids]
    ordered = young + sorted_by_fitness(rest, minimize)
    return ordered[:size]


def select_by_roulette(
    population: list[Individual],
    size: int,
    minimize: bool,
    rng: np.random.Generator,
    args: dict[str, Any],
) -> list[Individual]:
    selected = []
    candidates = population.copy()
    while len(selected) < size and candidates:
        weights = selection_weights(candidates, minimize)
        index = int(rng.choice(len(candidates), p=weights))
        selected.append(candidates.pop(index))
    return selected


def select_by_walk(
    population: list[Individual],
    size: int,
    minimize: bool,
    rng: np.random.Generator,
    args: dict[str, Any],
) -> list[Individual]:
    walk_rate = args["walk_rate"]
    selected = []
    candidates = sorted_by_fitness(population, minimize)
    while len(selected) < size and candidates:
        for individual in candidates.copy():
            if rng.random() < walk_rate:
                selected.append(individual)
                remove_identity(candidates, individual)
                break
        else:
            selected.append(candidates.pop(0))
    return selected[:size]


def select_by_tournament(
    population: list[Individual],
    size: int,
    minimize: bool,
    rng: np.random.Generator,
    args: dict[str, Any],
) -> list[Individual]:
    selected = []
    candidates = population.copy()
    tournament_size = min(args["tournament_size"], len(candidates))
    while len(selected) < size and candidates:
        indices = rng.choice(len(candidates), size=tournament_size, replace=False)
        competitors = [candidates[int(index)] for index in indices]
        winner = sorted_by_fitness(competitors, minimize)[0]
        selected.append(winner)
        remove_identity(candidates, winner)
        tournament_size = min(args["tournament_size"], len(candidates))
    return selected


def select_by_uniform(
    population: list[Individual],
    size: int,
    minimize: bool,
    rng: np.random.Generator,
    args: dict[str, Any],
) -> list[Individual]:
    indices = rng.choice(len(population), size=min(size, len(population)), replace=False)
    return [population[int(index)] for index in indices]


SELECTION_METHODS: dict[str, SelectionMethod] = {
    "cutoff": select_by_cutoff,
    "graceful_cutoff": select_by_graceful_cutoff,
    "roulette": select_by_roulette,
    "walk": select_by_walk,
    "tournament": select_by_tournament,
}

PARENT_SELECTION_METHODS: dict[str, SelectionMethod] = {
    "uniform": select_by_uniform,
    "roulette": select_by_roulette,
    "walk": select_by_walk,
    "tournament": select_by_tournament,
    "cutoff": select_by_cutoff,
}


def selection_weights(population: list[Individual], minimize: bool) -> np.ndarray:
    fitnesses = np.array([individual.fitness for individual in population], dtype=float)
    if minimize:
        scores = np.max(fitnesses) - fitnesses
    else:
        scores = fitnesses - np.min(fitnesses)
    scores = scores + 1e-12
    total = float(np.sum(scores))
    if total == 0.0:
        return np.full(len(population), 1.0 / len(population))
    return scores / total


def remove_identity(population: list[Individual], individual: Individual) -> None:
    for index, candidate in enumerate(population):
        if candidate is individual:
            population.pop(index)
            return


def mutate_genome(
    genome: Any,
    rng: np.random.Generator,
    problem: Any,
    mutation_strength: float,
) -> Any:
    array = np.asarray(genome).copy()
    lower, upper = bounds_for(problem, array)

    if np.issubdtype(array.dtype, np.integer):
        dimension = int(rng.integers(0, array.size))
        flat = array.reshape(-1)
        flat_lower = lower.reshape(-1)
        flat_upper = upper.reshape(-1)
        flat[dimension] = rng.integers(
            int(flat_lower[dimension]),
            int(flat_upper[dimension]) + 1,
        )
        return array

    scale = mutation_strength * (upper - lower)
    scale = np.where(scale == 0.0, mutation_strength, scale)
    mutated = array.astype(float) + rng.normal(0.0, scale, size=array.shape)
    return np.clip(mutated, lower, upper)


def recombine_genomes(genome_a: Any, genome_b: Any, rng: np.random.Generator, problem: Any) -> Any:
    array_a = np.asarray(genome_a)
    array_b = np.asarray(genome_b)
    mask = rng.random(size=array_a.shape) < 0.5
    child = np.where(mask, array_a, array_b)
    lower, upper = bounds_for(problem, child)
    child = np.clip(child, lower, upper)
    if np.issubdtype(array_a.dtype, np.integer) and np.issubdtype(array_b.dtype, np.integer):
        return child.astype(int)
    return child.astype(float)


def bounds_for(problem: Any, genome: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray(getattr(problem, "lower_bound", -np.inf), dtype=float)
    upper = np.asarray(getattr(problem, "upper_bound", np.inf), dtype=float)
    if lower.shape == ():
        lower = np.full(genome.shape, float(lower))
    if upper.shape == ():
        upper = np.full(genome.shape, float(upper))
    return lower, upper


def copy_genome(genome: Any) -> Any:
    if isinstance(genome, np.ndarray):
        return genome.copy()
    return np.asarray(genome).copy()
