from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.experiment import OptimizationStep, RunContext, RunResult, to_jsonable

from .base import Optimizer, shared_initial_population


@dataclass
class ArchiveEntry:
    solution: Any
    objectives: np.ndarray


@dataclass
class MOEAIndividual:
    solution: np.ndarray
    objectives: np.ndarray | None = None
    rank: int = 0
    crowding_distance: float = 0.0

    def clone(self) -> "MOEAIndividual":
        objectives = None if self.objectives is None else self.objectives.copy()
        return MOEAIndividual(
            solution=np.asarray(self.solution).copy(),
            objectives=objectives,
            rank=self.rank,
            crowding_distance=self.crowding_distance,
        )


@dataclass
class ParetoRandomSearchOptimizer(Optimizer):
    name: str = "pareto_random_search"
    candidates_per_iteration: int = 32
    max_archive_size: int = 100

    def run(
        self,
        problem: Any,
        context: RunContext,
        max_iterations: int,
    ) -> RunResult:
        if self.candidates_per_iteration <= 0:
            raise ValueError("candidates_per_iteration must be positive.")
        if self.max_archive_size <= 0:
            raise ValueError("max_archive_size must be positive.")

        objective_count = int(getattr(problem, "objective_count", 1))
        if objective_count <= 1:
            raise ValueError("ParetoRandomSearchOptimizer requires vector objectives.")
        objectives_minimize = list(
            getattr(problem, "objectives_minimize", [True] * objective_count)
        )

        archive: list[ArchiveEntry] = []
        samples: list[ArchiveEntry] = []
        steps: list[OptimizationStep] = []
        evaluation_count = 0

        for iteration in range(max_iterations):
            for _ in range(self.candidates_per_iteration):
                solution = problem.sample_solution(context.rng)
                objectives = np.asarray(problem.evaluate(solution), dtype=float).reshape(-1)
                if objectives.size != objective_count:
                    raise ValueError(
                        f"Expected {objective_count} objectives, got {objectives.size}."
                    )
                evaluation_count += 1
                sample = ArchiveEntry(
                    solution=np.asarray(solution).copy(),
                    objectives=objectives,
                )
                samples.append(sample)
                archive = update_archive(
                    archive,
                    sample,
                    objectives_minimize,
                )
                if len(archive) > self.max_archive_size:
                    archive = truncate_archive(
                        archive,
                        self.max_archive_size,
                        objectives_minimize,
                    )

            steps.append(
                OptimizationStep(
                    iteration=iteration,
                    evaluation_count=evaluation_count,
                    current_solutions=[
                        np.asarray(entry.solution).copy() for entry in archive
                    ],
                )
            )

        return RunResult(
            steps=steps,
            metadata={
                "optimizer": self.name,
                "candidates_per_iteration": self.candidates_per_iteration,
                "max_archive_size": self.max_archive_size,
                "evaluations": evaluation_count,
                "archive_size": len(archive),
                "archive": [
                    {
                        "solution": to_jsonable(entry.solution),
                        "objectives": entry.objectives.tolist(),
                    }
                    for entry in archive
                ],
                "samples": [
                    {
                        "solution": to_jsonable(entry.solution),
                        "objectives": entry.objectives.tolist(),
                    }
                    for entry in samples
                ],
            },
        )

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data.update(
            {
                "candidates_per_iteration": self.candidates_per_iteration,
                "max_archive_size": self.max_archive_size,
            }
        )
        return data


@dataclass
class MultiObjectiveEvolutionaryOptimizer(Optimizer):
    name: str = "multi_objective_evolutionary"
    population_size: int = 80
    offspring_size: int | None = None
    crossover_probability: float = 0.9
    mutation_probability: float | None = None
    crossover_eta: float = 15.0
    mutation_eta: float = 20.0
    tournament_size: int = 2
    max_archive_size: int = 200

    def run(
        self,
        problem: Any,
        context: RunContext,
        max_iterations: int,
    ) -> RunResult:
        if self.population_size <= 0:
            raise ValueError("population_size must be positive.")
        if self.max_archive_size <= 0:
            raise ValueError("max_archive_size must be positive.")

        objective_count = int(getattr(problem, "objective_count", 1))
        if objective_count <= 1:
            raise ValueError(
                "MultiObjectiveEvolutionaryOptimizer requires vector objectives."
            )
        objectives_minimize = list(
            getattr(problem, "objectives_minimize", [True] * objective_count)
        )
        if len(objectives_minimize) != objective_count:
            raise ValueError("objectives_minimize must match objective_count.")

        lower, upper = problem_bounds(problem)
        binary_variation = is_binary_problem(problem)
        mutation_probability = (
            self.mutation_probability
            if self.mutation_probability is not None
            else 1.0 / max(1, int(getattr(problem, "dimension", 1)))
        )
        offspring_size = self.offspring_size or self.population_size

        shared = shared_initial_population(
            context, self.population_size, int(getattr(problem, "dimension"))
        )
        initial_solutions = (
            shared
            if shared is not None
            else [problem.sample_solution(context.rng) for _ in range(self.population_size)]
        )
        population = [
            MOEAIndividual(np.asarray(solution).copy()) for solution in initial_solutions
        ]
        samples: list[ArchiveEntry] = []
        evaluation_count = evaluate_moea_missing(
            population,
            problem,
            objective_count,
            samples,
        )
        population = nsga_survival(
            population,
            self.population_size,
            objectives_minimize,
        )
        archive = truncate_archive(
            [
                ArchiveEntry(individual.solution.copy(), individual.objectives.copy())
                for individual in nondominated_individuals(population)
                if individual.objectives is not None
            ],
            self.max_archive_size,
            objectives_minimize,
        )

        steps: list[OptimizationStep] = [
            OptimizationStep(
                iteration=0,
                evaluation_count=evaluation_count,
                current_solutions=[
                    individual.solution.copy() for individual in population
                ],
            )
        ]

        for generation in range(1, max_iterations):
            offspring = []
            while len(offspring) < offspring_size:
                first = select_moea_parent(population, self.tournament_size, context.rng)
                second = select_moea_parent(population, self.tournament_size, context.rng)
                child_a, child_b = make_moea_children(
                    first.solution,
                    second.solution,
                    lower,
                    upper,
                    context.rng,
                    self.crossover_probability,
                    self.crossover_eta,
                    mutation_probability,
                    self.mutation_eta,
                    binary_variation,
                )
                offspring.append(MOEAIndividual(child_a))
                if len(offspring) < offspring_size:
                    offspring.append(MOEAIndividual(child_b))

            evaluation_count += evaluate_moea_missing(
                offspring,
                problem,
                objective_count,
                samples,
            )
            population = nsga_survival(
                population + offspring,
                self.population_size,
                objectives_minimize,
            )
            archive = update_archive_from_population(
                archive,
                population,
                objectives_minimize,
                self.max_archive_size,
            )
            steps.append(
                OptimizationStep(
                    iteration=generation,
                    evaluation_count=evaluation_count,
                    current_solutions=[
                        individual.solution.copy() for individual in population
                    ],
                )
            )

        return RunResult(
            steps=steps,
            metadata={
                "optimizer": self.name,
                "population_size": self.population_size,
                "offspring_size": offspring_size,
                "crossover_probability": self.crossover_probability,
                "mutation_probability": mutation_probability,
                "crossover_eta": self.crossover_eta,
                "mutation_eta": self.mutation_eta,
                "tournament_size": self.tournament_size,
                "max_archive_size": self.max_archive_size,
                "evaluations": evaluation_count,
                "archive_size": len(archive),
                "archive": [
                    {
                        "solution": to_jsonable(entry.solution),
                        "objectives": entry.objectives.tolist(),
                    }
                    for entry in archive
                ],
                "samples": [
                    {
                        "solution": to_jsonable(entry.solution),
                        "objectives": entry.objectives.tolist(),
                    }
                    for entry in samples
                ],
            },
        )

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data.update(
            {
                "population_size": self.population_size,
                "offspring_size": self.offspring_size,
                "crossover_probability": self.crossover_probability,
                "mutation_probability": self.mutation_probability,
                "crossover_eta": self.crossover_eta,
                "mutation_eta": self.mutation_eta,
                "tournament_size": self.tournament_size,
                "max_archive_size": self.max_archive_size,
            }
        )
        return data


def update_archive(
    archive: list[ArchiveEntry],
    candidate: ArchiveEntry,
    objectives_minimize: list[bool],
) -> list[ArchiveEntry]:
    if any(
        same_objectives(entry.objectives, candidate.objectives)
        and np.array_equal(entry.solution, candidate.solution)
        for entry in archive
    ):
        return archive

    if any(
        dominates(entry.objectives, candidate.objectives, objectives_minimize)
        for entry in archive
    ):
        return archive

    return [
        entry
        for entry in archive
        if not dominates(candidate.objectives, entry.objectives, objectives_minimize)
    ] + [candidate]


def dominates(
    first: np.ndarray,
    second: np.ndarray,
    objectives_minimize: list[bool],
) -> bool:
    first_comparable = comparable_objectives(first, objectives_minimize)
    second_comparable = comparable_objectives(second, objectives_minimize)
    return bool(
        np.all(first_comparable <= second_comparable)
        and np.any(first_comparable < second_comparable)
    )


def comparable_objectives(
    objectives: np.ndarray,
    objectives_minimize: list[bool],
) -> np.ndarray:
    signs = np.array([1.0 if minimize else -1.0 for minimize in objectives_minimize])
    return objectives * signs


def same_objectives(first: np.ndarray, second: np.ndarray) -> bool:
    return bool(np.array_equal(first, second))


def truncate_archive(
    archive: list[ArchiveEntry],
    max_archive_size: int,
    objectives_minimize: list[bool],
) -> list[ArchiveEntry]:
    distances = crowding_distances(archive, objectives_minimize)
    ranked = sorted(
        range(len(archive)),
        key=lambda index: (
            distances[index],
            *(-value for value in comparable_objectives(
                archive[index].objectives,
                objectives_minimize,
            )),
        ),
        reverse=True,
    )
    selected = sorted(ranked[:max_archive_size])
    return [archive[index] for index in selected]


def crowding_distances(
    archive: list[ArchiveEntry],
    objectives_minimize: list[bool],
) -> np.ndarray:
    if len(archive) == 0:
        return np.array([], dtype=float)
    if len(archive) <= 2:
        return np.full(len(archive), np.inf)

    matrix = np.vstack(
        [
            comparable_objectives(entry.objectives, objectives_minimize)
            for entry in archive
        ]
    )
    distances = np.zeros(len(archive), dtype=float)

    for objective_index in range(matrix.shape[1]):
        order = np.argsort(matrix[:, objective_index])
        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf
        minimum = matrix[order[0], objective_index]
        maximum = matrix[order[-1], objective_index]
        span = maximum - minimum
        if span == 0.0:
            continue
        for position in range(1, len(order) - 1):
            previous_value = matrix[order[position - 1], objective_index]
            next_value = matrix[order[position + 1], objective_index]
            distances[order[position]] += (next_value - previous_value) / span

    return distances


def problem_bounds(problem: Any) -> tuple[np.ndarray, np.ndarray]:
    dimension = int(getattr(problem, "dimension"))
    if hasattr(problem, "upper_bounds"):
        upper = np.asarray(problem.upper_bounds(), dtype=float).reshape(-1)
    else:
        upper = np.full(dimension, float(getattr(problem, "upper_bound", 1.0)))
    lower_value = getattr(problem, "lower_bound", 0.0)
    lower = np.asarray(lower_value, dtype=float)
    if lower.shape == ():
        lower = np.full(dimension, float(lower))
    else:
        lower = lower.reshape(-1)
    if lower.size != dimension or upper.size != dimension:
        raise ValueError("Problem bounds must match problem dimension.")
    return lower, upper


def evaluate_moea_missing(
    population: list[MOEAIndividual],
    problem: Any,
    objective_count: int,
    samples: list[ArchiveEntry],
) -> int:
    evaluations = 0
    for individual in population:
        if individual.objectives is not None:
            continue
        objectives = np.asarray(problem.evaluate(individual.solution), dtype=float).reshape(-1)
        if objectives.size != objective_count or not np.all(np.isfinite(objectives)):
            raise ValueError(
                f"Expected {objective_count} finite objectives, got {objectives}."
            )
        individual.objectives = objectives
        samples.append(ArchiveEntry(individual.solution.copy(), objectives.copy()))
        evaluations += 1
    return evaluations


def nsga_survival(
    population: list[MOEAIndividual],
    size: int,
    objectives_minimize: list[bool],
) -> list[MOEAIndividual]:
    fronts = nondominated_sort(population, objectives_minimize)
    selected: list[MOEAIndividual] = []
    for rank, front in enumerate(fronts):
        assign_crowding_distances(front, objectives_minimize)
        for individual in front:
            individual.rank = rank
        if len(selected) + len(front) <= size:
            selected.extend(front)
            continue
        remaining = size - len(selected)
        selected.extend(
            sorted(
                front,
                key=lambda individual: individual.crowding_distance,
                reverse=True,
            )[:remaining]
        )
        break
    return [individual.clone() for individual in selected]


def nondominated_sort(
    population: list[MOEAIndividual],
    objectives_minimize: list[bool],
) -> list[list[MOEAIndividual]]:
    objectives = [individual.objectives for individual in population]
    if any(values is None for values in objectives):
        raise ValueError("All individuals must be evaluated before sorting.")

    dominates_sets: list[list[int]] = [[] for _ in population]
    dominated_counts = [0 for _ in population]
    fronts: list[list[int]] = [[]]
    for first_index, first in enumerate(population):
        for second_index, second in enumerate(population):
            if first_index == second_index:
                continue
            if dominates(first.objectives, second.objectives, objectives_minimize):
                dominates_sets[first_index].append(second_index)
            elif dominates(second.objectives, first.objectives, objectives_minimize):
                dominated_counts[first_index] += 1
        if dominated_counts[first_index] == 0:
            fronts[0].append(first_index)

    front_index = 0
    while front_index < len(fronts) and fronts[front_index]:
        next_front: list[int] = []
        for first_index in fronts[front_index]:
            for second_index in dominates_sets[first_index]:
                dominated_counts[second_index] -= 1
                if dominated_counts[second_index] == 0:
                    next_front.append(second_index)
        if next_front:
            fronts.append(next_front)
        front_index += 1

    return [[population[index] for index in front] for front in fronts if front]


def assign_crowding_distances(
    front: list[MOEAIndividual],
    objectives_minimize: list[bool],
) -> None:
    if not front:
        return
    if len(front) <= 2:
        for individual in front:
            individual.crowding_distance = float("inf")
        return

    matrix = np.vstack(
        [
            comparable_objectives(individual.objectives, objectives_minimize)
            for individual in front
        ]
    )
    distances = np.zeros(len(front), dtype=float)
    for objective_index in range(matrix.shape[1]):
        order = np.argsort(matrix[:, objective_index])
        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf
        span = matrix[order[-1], objective_index] - matrix[order[0], objective_index]
        if span == 0.0:
            continue
        for position in range(1, len(order) - 1):
            previous_value = matrix[order[position - 1], objective_index]
            next_value = matrix[order[position + 1], objective_index]
            distances[order[position]] += (next_value - previous_value) / span

    for individual, distance in zip(front, distances):
        individual.crowding_distance = float(distance)


def select_moea_parent(
    population: list[MOEAIndividual],
    tournament_size: int,
    rng: np.random.Generator,
) -> MOEAIndividual:
    tournament_size = max(1, min(tournament_size, len(population)))
    indices = rng.choice(len(population), size=tournament_size, replace=False)
    competitors = [population[int(index)] for index in indices]
    return sorted(
        competitors,
        key=lambda individual: (individual.rank, -individual.crowding_distance),
    )[0]


def make_moea_children(
    first: np.ndarray,
    second: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    crossover_probability: float,
    crossover_eta: float,
    mutation_probability: float,
    mutation_eta: float,
    binary_variation: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if binary_variation:
        return make_binary_moea_children(
            first,
            second,
            rng,
            crossover_probability,
            mutation_probability,
        )
    if rng.random() < crossover_probability:
        child_a, child_b = simulated_binary_crossover(
            first,
            second,
            lower,
            upper,
            rng,
            crossover_eta,
        )
    else:
        child_a, child_b = first.copy(), second.copy()
    child_a = polynomial_mutation(
        child_a,
        lower,
        upper,
        rng,
        mutation_probability,
        mutation_eta,
    )
    child_b = polynomial_mutation(
        child_b,
        lower,
        upper,
        rng,
        mutation_probability,
        mutation_eta,
    )
    return child_a, child_b


def make_binary_moea_children(
    first: np.ndarray,
    second: np.ndarray,
    rng: np.random.Generator,
    crossover_probability: float,
    mutation_probability: float,
) -> tuple[np.ndarray, np.ndarray]:
    parent_a = np.asarray(first, dtype=int).reshape(-1)
    parent_b = np.asarray(second, dtype=int).reshape(-1)
    if rng.random() < crossover_probability:
        mask = rng.random(parent_a.size) < 0.5
        child_a = np.where(mask, parent_a, parent_b)
        child_b = np.where(mask, parent_b, parent_a)
    else:
        child_a = parent_a.copy()
        child_b = parent_b.copy()
    child_a = bit_flip_mutation(child_a, rng, mutation_probability)
    child_b = bit_flip_mutation(child_b, rng, mutation_probability)
    return child_a, child_b


def bit_flip_mutation(
    solution: np.ndarray,
    rng: np.random.Generator,
    mutation_probability: float,
) -> np.ndarray:
    mutated = np.asarray(solution, dtype=int).copy()
    mask = rng.random(mutated.size) < mutation_probability
    mutated[mask] = 1 - mutated[mask]
    return mutated


def is_binary_problem(problem: Any) -> bool:
    if getattr(problem, "variable_type", None) == "binary":
        return True
    metadata = getattr(problem, "metadata", {})
    if isinstance(metadata, dict) and metadata.get("variable_type") == "binary":
        return True
    return False


def simulated_binary_crossover(
    first: np.ndarray,
    second: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    eta: float,
) -> tuple[np.ndarray, np.ndarray]:
    child_a = first.astype(float).copy()
    child_b = second.astype(float).copy()
    for index in range(first.size):
        if rng.random() > 0.5:
            continue
        first_value = min(first[index], second[index])
        second_value = max(first[index], second[index])
        if abs(first_value - second_value) <= 1e-14:
            continue
        low = lower[index]
        high = upper[index]
        beta = 1.0 + 2.0 * (first_value - low) / (second_value - first_value)
        alpha = 2.0 - beta ** -(eta + 1.0)
        rand = rng.random()
        if rand <= 1.0 / alpha:
            beta_q = (rand * alpha) ** (1.0 / (eta + 1.0))
        else:
            beta_q = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1.0))
        value_a = 0.5 * (
            first_value + second_value - beta_q * (second_value - first_value)
        )

        beta = 1.0 + 2.0 * (high - second_value) / (second_value - first_value)
        alpha = 2.0 - beta ** -(eta + 1.0)
        if rand <= 1.0 / alpha:
            beta_q = (rand * alpha) ** (1.0 / (eta + 1.0))
        else:
            beta_q = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1.0))
        value_b = 0.5 * (
            first_value + second_value + beta_q * (second_value - first_value)
        )

        if rng.random() < 0.5:
            child_a[index], child_b[index] = value_b, value_a
        else:
            child_a[index], child_b[index] = value_a, value_b
    return np.clip(child_a, lower, upper), np.clip(child_b, lower, upper)


def polynomial_mutation(
    solution: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    mutation_probability: float,
    eta: float,
) -> np.ndarray:
    mutated = solution.astype(float).copy()
    for index in range(mutated.size):
        if rng.random() >= mutation_probability:
            continue
        span = upper[index] - lower[index]
        if span <= 0.0:
            continue
        value = mutated[index]
        delta_1 = (value - lower[index]) / span
        delta_2 = (upper[index] - value) / span
        rand = rng.random()
        mutation_power = 1.0 / (eta + 1.0)
        if rand < 0.5:
            xy = 1.0 - delta_1
            value_delta = (
                2.0 * rand
                + (1.0 - 2.0 * rand) * xy ** (eta + 1.0)
            ) ** mutation_power - 1.0
        else:
            xy = 1.0 - delta_2
            value_delta = 1.0 - (
                2.0 * (1.0 - rand)
                + 2.0 * (rand - 0.5) * xy ** (eta + 1.0)
            ) ** mutation_power
        mutated[index] = value + value_delta * span
    return np.clip(mutated, lower, upper)


def nondominated_individuals(
    population: list[MOEAIndividual],
) -> list[MOEAIndividual]:
    return [individual for individual in population if individual.rank == 0]


def update_archive_from_population(
    archive: list[ArchiveEntry],
    population: list[MOEAIndividual],
    objectives_minimize: list[bool],
    max_archive_size: int,
) -> list[ArchiveEntry]:
    updated = archive
    for individual in population:
        if individual.objectives is None:
            continue
        updated = update_archive(
            updated,
            ArchiveEntry(individual.solution.copy(), individual.objectives.copy()),
            objectives_minimize,
        )
    if len(updated) > max_archive_size:
        updated = truncate_archive(updated, max_archive_size, objectives_minimize)
    return updated
