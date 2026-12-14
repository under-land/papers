from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.experiment import OptimizationStep, RunContext, RunResult, to_jsonable

from .base import Optimizer, shared_initial_population
from .multiobjective import (
    ArchiveEntry,
    MOEAIndividual,
    assign_crowding_distances,
    comparable_objectives,
    is_binary_problem,
    nondominated_sort,
    truncate_archive,
    update_archive,
)


@dataclass
class CMAESCandidate:
    solution: np.ndarray
    distribution_solution: np.ndarray
    step: np.ndarray
    value: float | None = None
    objectives: np.ndarray | None = None
    rank: int = 0
    crowding_distance: float = 0.0


@dataclass
class CMAESOptimizer(Optimizer):
    """A-CMA-ES: Alice's adapted scalar, Pareto, and binary CMA-ES."""

    name: str = "a_cma_es"
    population_size: int | None = None
    parent_count: int | None = None
    initial_mean: Any | None = None
    initial_sigma: float | None = None
    min_sigma: float = 1e-12
    covariance_jitter: float = 1e-12
    max_archive_size: int = 200

    def run(
        self,
        problem: Any,
        context: RunContext,
        max_iterations: int,
    ) -> RunResult:
        dimension = int(getattr(problem, "dimension"))
        if dimension <= 0:
            raise ValueError("Problem dimension must be positive.")
        if self.max_archive_size <= 0:
            raise ValueError("max_archive_size must be positive.")
        if self.min_sigma <= 0.0:
            raise ValueError("min_sigma must be positive.")

        objective_count = int(getattr(problem, "objective_count", 1))
        multi_objective = objective_count > 1
        objectives_minimize = list(
            getattr(problem, "objectives_minimize", [True] * objective_count)
        )
        if multi_objective and len(objectives_minimize) != objective_count:
            raise ValueError("objectives_minimize must match objective_count.")

        lower, upper = optimizer_bounds(problem, dimension)
        if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
            raise ValueError("CMAESOptimizer requires finite problem bounds.")
        binary_problem = is_binary_problem(problem)
        max_sigma = max(float(np.max(upper - lower)), self.min_sigma)

        population_size = self.population_size or default_population_size(dimension)
        shared = shared_initial_population(context, population_size, dimension)

        mean = (
            np.mean(np.asarray(shared, dtype=float), axis=0)
            if shared is not None
            else initial_mean_for(
                problem, context.rng, dimension, lower, upper, self.initial_mean
            )
        )
        sigma = initial_sigma_for(lower, upper, self.initial_sigma)
        parent_count = self.parent_count or max(1, population_size // 2)
        if population_size <= 1:
            raise ValueError("population_size must be greater than one.")
        if parent_count <= 0 or parent_count > population_size:
            raise ValueError("parent_count must be in [1, population_size].")

        weights = recombination_weights(parent_count)
        effective_parent_count = 1.0 / float(np.sum(weights * weights))
        parameters = adaptation_parameters(dimension, effective_parent_count)
        covariance = (
            covariance_from_population(np.asarray(shared, dtype=float), mean, sigma)
            if shared is not None
            else initial_covariance(lower, upper)
        )
        evolution_path_sigma = np.zeros(dimension, dtype=float)
        evolution_path_covariance = np.zeros(dimension, dtype=float)
        chi_n = expected_normal_norm(dimension)

        steps: list[OptimizationStep] = []
        samples: list[ArchiveEntry] = []
        archive: list[ArchiveEntry] = []
        best_solution: np.ndarray | None = None
        best_value: float | None = None
        evaluation_count = 0

        for iteration in range(max_iterations):
            candidates = (
                candidates_from_population(shared, mean, sigma, binary_problem)
                if iteration == 0 and shared is not None
                else sample_candidates(
                    mean,
                    sigma,
                    covariance,
                    lower,
                    upper,
                    population_size,
                    context.rng,
                    self.covariance_jitter,
                    binary_problem,
                )
            )
            if multi_objective:
                evaluation_count += evaluate_multi_objective_candidates(
                    candidates,
                    problem,
                    objective_count,
                    samples,
                )
                selected = select_multi_objective_candidates(
                    candidates,
                    parent_count,
                    objectives_minimize,
                )
                for candidate in candidates:
                    archive = update_archive(
                        archive,
                        ArchiveEntry(
                            candidate.solution.copy(),
                            candidate.objectives.copy(),
                        ),
                        objectives_minimize,
                    )
                if len(archive) > self.max_archive_size:
                    archive = truncate_archive(
                        archive,
                        self.max_archive_size,
                        objectives_minimize,
                    )
                # A-CMA-ES exposes the complete evaluated population so its
                # generation states remain comparable to other population methods.
                current_solutions = [
                    candidate.solution.copy() for candidate in candidates
                ]
            else:
                evaluation_count += evaluate_scalar_candidates(candidates, problem)
                selected = select_scalar_candidates(
                    candidates,
                    parent_count,
                    bool(getattr(problem, "minimize", True)),
                )
                if best_value is None or scalar_is_better(
                    selected[0].value,
                    best_value,
                    bool(getattr(problem, "minimize", True)),
                ):
                    best_value = float(selected[0].value)
                    best_solution = selected[0].solution.copy()
                current_solutions = [
                    candidate.solution.copy() for candidate in selected
                ]

            old_mean = mean.copy()
            selected_steps = np.vstack([candidate.step for candidate in selected])
            selected_solutions = np.vstack(
                [candidate.distribution_solution for candidate in selected]
            )
            mean = np.sum(
                weights[:, np.newaxis] * selected_solutions,
                axis=0,
            )
            mean = np.clip(mean, lower, upper)
            weighted_step = np.sum(weights[:, np.newaxis] * selected_steps, axis=0)

            (
                covariance,
                evolution_path_sigma,
                evolution_path_covariance,
                sigma,
            ) = adapt_distribution(
                covariance=covariance,
                evolution_path_sigma=evolution_path_sigma,
                evolution_path_covariance=evolution_path_covariance,
                sigma=sigma,
                weighted_step=weighted_step,
                selected_steps=selected_steps,
                weights=weights,
                parameters=parameters,
                chi_n=chi_n,
                iteration=iteration,
                old_mean=old_mean,
                mean=mean,
                min_sigma=self.min_sigma,
                max_sigma=max_sigma,
            )
            steps.append(
                OptimizationStep(
                    iteration=iteration,
                    evaluation_count=evaluation_count,
                    current_solutions=current_solutions,
                )
            )

        metadata: dict[str, Any] = {
            "optimizer": self.name,
            "population_size": population_size,
            "parent_count": parent_count,
            "initial_sigma": self.initial_sigma,
            "final_sigma": sigma,
            "evaluations": evaluation_count,
            "variable_handling": "threshold_binary" if binary_problem else "continuous",
            "alice_variant": "A-CMA-ES",
            "shared_initial_population": shared is not None,
        }
        if multi_objective:
            metadata.update(
                {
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
                }
            )
        else:
            metadata.update(
                {
                    "best_solution": to_jsonable(best_solution),
                    "best_value": best_value,
                }
            )
        return RunResult(steps=steps, metadata=metadata)

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data.update(
            to_jsonable(
                {
                    "population_size": self.population_size,
                    "parent_count": self.parent_count,
                    "initial_mean": self.initial_mean,
                    "initial_sigma": self.initial_sigma,
                    "min_sigma": self.min_sigma,
                    "covariance_jitter": self.covariance_jitter,
                    "max_archive_size": self.max_archive_size,
                }
            )
        )
        return data


def default_population_size(dimension: int) -> int:
    return 4 + int(3 * math.log(dimension))


def recombination_weights(parent_count: int) -> np.ndarray:
    raw = np.log(parent_count + 0.5) - np.log(np.arange(1, parent_count + 1))
    weights = raw / np.sum(raw)
    return weights.astype(float)


def adaptation_parameters(
    dimension: int,
    effective_parent_count: float,
) -> dict[str, float]:
    c_sigma = (effective_parent_count + 2.0) / (
        dimension + effective_parent_count + 5.0
    )
    d_sigma = (
        1.0
        + 2.0
        * max(
            0.0,
            math.sqrt((effective_parent_count - 1.0) / (dimension + 1.0)) - 1.0,
        )
        + c_sigma
    )
    c_c = (4.0 + effective_parent_count / dimension) / (
        dimension + 4.0 + 2.0 * effective_parent_count / dimension
    )
    c_1 = 2.0 / ((dimension + 1.3) ** 2 + effective_parent_count)
    c_mu = min(
        1.0 - c_1,
        2.0
        * (effective_parent_count - 2.0 + 1.0 / effective_parent_count)
        / ((dimension + 2.0) ** 2 + effective_parent_count),
    )
    return {
        "c_sigma": c_sigma,
        "d_sigma": d_sigma,
        "c_c": c_c,
        "c_1": c_1,
        "c_mu": c_mu,
        "effective_parent_count": effective_parent_count,
    }


def expected_normal_norm(dimension: int) -> float:
    correction = 1.0 - 1.0 / (4.0 * dimension) + 1.0 / (21.0 * dimension**2)
    return math.sqrt(dimension) * correction


def optimizer_bounds(problem: Any, dimension: int) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(problem, "upper_bounds"):
        upper = np.asarray(problem.upper_bounds(), dtype=float).reshape(-1)
    else:
        upper = np.asarray(getattr(problem, "upper_bound", 1.0), dtype=float)
    lower = np.asarray(getattr(problem, "lower_bound", 0.0), dtype=float)
    if lower.shape == ():
        lower = np.full(dimension, float(lower))
    else:
        lower = lower.reshape(-1)
    if upper.shape == ():
        upper = np.full(dimension, float(upper))
    else:
        upper = upper.reshape(-1)
    if lower.size != dimension or upper.size != dimension:
        raise ValueError("Problem bounds must match problem dimension.")
    if np.any(upper <= lower):
        raise ValueError("Every upper bound must be greater than its lower bound.")
    return lower, upper


def initial_mean_for(
    problem: Any,
    rng: np.random.Generator,
    dimension: int,
    lower: np.ndarray,
    upper: np.ndarray,
    initial_mean: Any | None,
) -> np.ndarray:
    if initial_mean is None:
        mean = np.asarray(problem.sample_solution(rng), dtype=float).reshape(-1)
    else:
        mean = np.asarray(initial_mean, dtype=float).reshape(-1)
    if mean.size != dimension:
        raise ValueError("initial_mean must match problem dimension.")
    return np.clip(mean, lower, upper)


def initial_sigma_for(
    lower: np.ndarray,
    upper: np.ndarray,
    initial_sigma: float | None,
) -> float:
    if initial_sigma is not None:
        if initial_sigma <= 0.0:
            raise ValueError("initial_sigma must be positive.")
        return float(initial_sigma)
    return float(0.3 * np.mean(upper - lower))


def initial_covariance(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    span = upper - lower
    mean_span = float(np.mean(span))
    scaled = np.where(span > 0.0, span / mean_span, 1.0)
    return np.diag(scaled * scaled)


def covariance_from_population(
    population: np.ndarray, mean: np.ndarray, sigma: float
) -> np.ndarray:
    centered = (population - mean) / sigma
    if len(population) <= 1:
        return np.eye(mean.size)
    covariance = centered.T @ centered / float(len(population) - 1)
    return repair_covariance(covariance, 1e-12)


def candidates_from_population(
    population: np.ndarray, mean: np.ndarray, sigma: float, binary_problem: bool
) -> list[CMAESCandidate]:
    candidates = []
    for row in np.asarray(population, dtype=float):
        distribution_solution = row.copy()
        candidates.append(CMAESCandidate(
            solution=solution_for_problem(distribution_solution, binary_problem),
            distribution_solution=distribution_solution,
            step=(distribution_solution - mean) / sigma,
        ))
    return candidates


def sample_candidates(
    mean: np.ndarray,
    sigma: float,
    covariance: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    population_size: int,
    rng: np.random.Generator,
    covariance_jitter: float,
    binary_problem: bool,
) -> list[CMAESCandidate]:
    covariance = repair_covariance(covariance, covariance_jitter)
    factor = np.linalg.cholesky(covariance)
    candidates = []
    for _ in range(population_size):
        normal_step = rng.normal(0.0, 1.0, size=mean.size)
        step = factor @ normal_step
        distribution_solution = np.clip(mean + sigma * step, lower, upper)
        solution = solution_for_problem(distribution_solution, binary_problem)
        candidates.append(
            CMAESCandidate(
                solution=solution,
                distribution_solution=distribution_solution,
                step=(distribution_solution - mean) / sigma,
            )
        )
    return candidates


def solution_for_problem(
    distribution_solution: np.ndarray,
    binary_problem: bool,
) -> np.ndarray:
    if binary_problem:
        return (distribution_solution >= 0.5).astype(int)
    return distribution_solution


def repair_covariance(covariance: np.ndarray, jitter: float) -> np.ndarray:
    symmetric = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    eigenvalues = np.maximum(eigenvalues, jitter)
    repaired = (eigenvectors * eigenvalues) @ eigenvectors.T
    return 0.5 * (repaired + repaired.T)


def evaluate_scalar_candidates(candidates: list[CMAESCandidate], problem: Any) -> int:
    for candidate in candidates:
        value = problem.evaluate(candidate.solution)
        candidate.value = float(value)
        if not math.isfinite(candidate.value):
            raise ValueError(
                f"Expected finite scalar objective, got {candidate.value}."
            )
    return len(candidates)


def evaluate_multi_objective_candidates(
    candidates: list[CMAESCandidate],
    problem: Any,
    objective_count: int,
    samples: list[ArchiveEntry],
) -> int:
    for candidate in candidates:
        objectives = np.asarray(
            problem.evaluate(candidate.solution),
            dtype=float,
        ).reshape(-1)
        if objectives.size != objective_count or not np.all(np.isfinite(objectives)):
            raise ValueError(
                f"Expected {objective_count} finite objectives, got {objectives}."
            )
        candidate.objectives = objectives
        samples.append(ArchiveEntry(candidate.solution.copy(), objectives.copy()))
    return len(candidates)


def select_scalar_candidates(
    candidates: list[CMAESCandidate],
    parent_count: int,
    minimize: bool,
) -> list[CMAESCandidate]:
    return sorted(
        candidates,
        key=lambda candidate: candidate.value,
        reverse=not minimize,
    )[:parent_count]


def select_multi_objective_candidates(
    candidates: list[CMAESCandidate],
    parent_count: int,
    objectives_minimize: list[bool],
) -> list[CMAESCandidate]:
    individuals = [
        MOEAIndividual(candidate.solution.copy(), candidate.objectives.copy())
        for candidate in candidates
    ]
    fronts = nondominated_sort(individuals, objectives_minimize)
    for rank, front in enumerate(fronts):
        assign_crowding_distances(front, objectives_minimize)
        for individual in front:
            individual.rank = rank

    for candidate, individual in zip(candidates, individuals):
        candidate.rank = individual.rank
        candidate.crowding_distance = individual.crowding_distance

    return sorted(
        candidates,
        key=lambda candidate: (
            candidate.rank,
            -candidate.crowding_distance,
            *comparable_objectives(candidate.objectives, objectives_minimize),
        ),
    )[:parent_count]


def scalar_is_better(value: float | None, incumbent: float, minimize: bool) -> bool:
    if value is None:
        return False
    if minimize:
        return value < incumbent
    return value > incumbent


def adapt_distribution(
    covariance: np.ndarray,
    evolution_path_sigma: np.ndarray,
    evolution_path_covariance: np.ndarray,
    sigma: float,
    weighted_step: np.ndarray,
    selected_steps: np.ndarray,
    weights: np.ndarray,
    parameters: dict[str, float],
    chi_n: float,
    iteration: int,
    old_mean: np.ndarray,
    mean: np.ndarray,
    min_sigma: float,
    max_sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    inverse_sqrt_covariance = inverse_square_root(covariance)
    effective_parent_count = parameters["effective_parent_count"]
    c_sigma = parameters["c_sigma"]
    d_sigma = parameters["d_sigma"]
    c_c = parameters["c_c"]
    c_1 = parameters["c_1"]
    c_mu = parameters["c_mu"]

    evolution_path_sigma = (
        (1.0 - c_sigma) * evolution_path_sigma
        + math.sqrt(c_sigma * (2.0 - c_sigma) * effective_parent_count)
        * (inverse_sqrt_covariance @ weighted_step)
    )
    path_norm = float(np.linalg.norm(evolution_path_sigma))
    left = path_norm / math.sqrt(
        1.0 - (1.0 - c_sigma) ** (2.0 * (iteration + 1))
    )
    h_sigma = float(left / chi_n < 1.4 + 2.0 / (old_mean.size + 1.0))
    evolution_path_covariance = (
        (1.0 - c_c) * evolution_path_covariance
        + h_sigma
        * math.sqrt(c_c * (2.0 - c_c) * effective_parent_count)
        * ((mean - old_mean) / sigma)
    )

    rank_mu = np.zeros_like(covariance)
    for weight, step in zip(weights, selected_steps):
        rank_mu += weight * np.outer(step, step)

    covariance = (
        (1.0 - c_1 - c_mu) * covariance
        + c_1
        * (
            np.outer(evolution_path_covariance, evolution_path_covariance)
            + (1.0 - h_sigma) * c_c * (2.0 - c_c) * covariance
        )
        + c_mu * rank_mu
    )
    # Work in log space and bound the global step size to the search-domain
    # width. Degenerate covariance directions can make the whitened path very
    # large; evaluating exp(exponent) directly can then overflow even though a
    # step size larger than the bounded domain has no useful meaning.
    exponent = (c_sigma / d_sigma) * (path_norm / chi_n - 1.0)
    log_sigma = math.log(max(float(sigma), min_sigma)) + exponent
    log_sigma = min(max(log_sigma, math.log(min_sigma)), math.log(max_sigma))
    sigma = math.exp(log_sigma)
    return (
        repair_covariance(covariance, 1e-12),
        evolution_path_sigma,
        evolution_path_covariance,
        sigma,
    )


def inverse_square_root(covariance: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(repair_covariance(covariance, 1e-12))
    inverse_roots = 1.0 / np.sqrt(np.maximum(eigenvalues, 1e-12))
    return (eigenvectors * inverse_roots) @ eigenvectors.T
