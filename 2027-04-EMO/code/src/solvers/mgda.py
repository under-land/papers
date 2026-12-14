"""Population-based multiple-gradient descent using TorchJD's MGDA core."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

import numpy as np
import torch
from torchjd.aggregation import MGDA

from src.experiment import OptimizationStep, RunContext, RunResult, to_jsonable

from .base import Optimizer, shared_initial_population
from .multiobjective import ArchiveEntry, truncate_archive, update_archive
from .pymoo_wrappers import is_binary_problem, problem_bounds


TORCHJD_VERSION = version("torchjd")


@dataclass
class MGDAOptimizer(Optimizer):
    """A-MGDA: synchronous pseudo-population descent around TorchJD's MGDA core."""

    name: str = "a_mgda"
    population_size: int = 20
    max_archive_size: int = 120
    learning_rate: float = 0.01
    finite_difference_step: float = 1e-4
    gradient_batch_size: int | None = None
    gradient_estimator: str = "population_least_squares"
    gradient_neighbor_count: int | None = None
    gradient_ridge: float = 1e-8
    gradient_normalization: str = "none"
    mgda_tolerance: float = 1e-3
    mgda_max_iterations: int = 100
    noise_std: float = 0.0

    def run(self, problem: Any, context: RunContext, max_iterations: int) -> RunResult:
        objective_count = int(getattr(problem, "objective_count", 1))
        if objective_count <= 1:
            raise ValueError("MGDAOptimizer requires vector objectives.")
        if is_binary_problem(problem):
            raise ValueError("MGDAOptimizer supports continuous decision variables only.")
        if self.learning_rate <= 0.0 or self.finite_difference_step <= 0.0:
            raise ValueError("learning_rate and finite_difference_step must be positive.")
        if self.gradient_normalization not in ("none", "l2", "loss", "loss_l2"):
            raise ValueError("gradient_normalization must be none, l2, loss, or loss_l2.")
        if self.gradient_estimator not in ("population_least_squares", "finite_difference"):
            raise ValueError("gradient_estimator must be population_least_squares or finite_difference.")
        if self.gradient_ridge < 0.0:
            raise ValueError("gradient_ridge must be non-negative.")
        dimension = int(getattr(problem, "dimension"))
        lower, upper = problem_bounds(problem, dimension)
        if self.population_size <= 0 or self.max_archive_size <= 0:
            raise ValueError("population_size and max_archive_size must be positive.")
        shared = shared_initial_population(context, self.population_size, dimension)
        population = (
            np.asarray(shared, dtype=float)
            if shared is not None
            else np.asarray(
                [problem.sample_solution(context.rng) for _ in range(self.population_size)],
                dtype=float,
            )
        )
        directions = list(getattr(problem, "objectives_minimize", []))
        if len(directions) != objective_count:
            raise ValueError("objectives_minimize must match objective_count.")
        signs = np.asarray([1.0 if minimize else -1.0 for minimize in directions])
        aggregator = MGDA(epsilon=self.mgda_tolerance, max_iters=self.mgda_max_iterations)
        steps = []
        samples = []
        objective_rows = []
        archive: list[ArchiveEntry] = []
        evaluation_count = 0
        for current in population:
            objectives = evaluate_objectives(problem, current, objective_count)
            objective_rows.append(objectives)
            samples.append({"solution": current.tolist(), "objectives": objectives.tolist()})
            archive = update_archive(
                archive, ArchiveEntry(current.copy(), objectives.copy()), directions
            )
            evaluation_count += 1
        objective_matrix = np.asarray(objective_rows)
        steps.append(OptimizationStep(
            iteration=0,
            evaluation_count=evaluation_count,
            current_solutions=[current.copy() for current in population],
        ))

        for iteration in range(1, max_iterations):
            next_population = []
            next_objectives = []
            population_jacobians = None
            if self.gradient_estimator == "population_least_squares":
                population_jacobians = estimate_population_jacobians(
                    population, objective_matrix,
                    neighbor_count=self.gradient_neighbor_count,
                    ridge=self.gradient_ridge,
                )
            for individual_index, (current, current_objectives) in enumerate(
                zip(population, objective_matrix)
            ):
                if population_jacobians is not None:
                    jacobian = population_jacobians[individual_index]
                else:
                    jacobian, used, gradient_samples = finite_difference_jacobian(
                        problem, current, objective_count, context.rng, lower, upper,
                        self.finite_difference_step, self.gradient_batch_size,
                    )
                    samples.extend(gradient_samples)
                    evaluation_count += used
                normalized = normalize_gradients(
                    jacobian * signs[:, None],
                    current_objectives * signs,
                    self.gradient_normalization,
                )
                direction = aggregator(
                    torch.as_tensor(normalized, dtype=torch.float64)
                ).detach().cpu().numpy()
                updated = current - self.learning_rate * direction
                if self.noise_std > 0.0:
                    updated += context.rng.normal(0.0, self.noise_std, size=updated.shape)
                updated = np.clip(updated, lower, upper)
                objectives = evaluate_objectives(problem, updated, objective_count)
                evaluation_count += 1
                samples.append({"solution": updated.tolist(), "objectives": objectives.tolist()})
                archive = update_archive(
                    archive, ArchiveEntry(updated.copy(), objectives.copy()), directions
                )
                next_population.append(updated)
                next_objectives.append(objectives)
            population = np.asarray(next_population)
            objective_matrix = np.asarray(next_objectives)
            if len(archive) > self.max_archive_size:
                archive = truncate_archive(archive, self.max_archive_size, directions)
            steps.append(OptimizationStep(
                iteration=iteration,
                evaluation_count=evaluation_count,
                current_solutions=[current.copy() for current in population],
            ))

        return RunResult(
            steps=steps,
            metadata=to_jsonable({
                "optimizer": self.name,
                "backend": "torchjd",
                "backend_version": TORCHJD_VERSION,
                "implementation": "torchjd.aggregation.MGDA",
                "alice_variant": "A-MGDA synchronous pseudo-population",
                "literature": "Sener and Koltun, NeurIPS 2018, Algorithm 2",
                "literature_url": "https://proceedings.neurips.cc/paper/2018/hash/432aca3a1e345e339f35a30c8f65edce-Abstract.html",
                "seed": context.seed,
                "learning_rate": self.learning_rate,
                "finite_difference_step": self.finite_difference_step,
                "gradient_batch_size": self.gradient_batch_size,
                "gradient_estimator": self.gradient_estimator,
                "gradient_neighbor_count": self.gradient_neighbor_count,
                "gradient_ridge": self.gradient_ridge,
                "gradient_normalization": self.gradient_normalization,
                "mgda_tolerance": self.mgda_tolerance,
                "mgda_max_iterations": self.mgda_max_iterations,
                "noise_std": self.noise_std,
                "population_size": self.population_size,
                "max_archive_size": self.max_archive_size,
                "shared_initial_population": shared is not None,
                "evaluations": evaluation_count,
                "evaluations_per_full_generation": self.population_size,
                "population_updates": max(0, max_iterations - 1),
                "archive_size": len(archive),
                "archive": [
                    {"solution": entry.solution.tolist(), "objectives": entry.objectives.tolist()}
                    for entry in archive
                ],
                "samples": samples,
            }),
        )

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data.update(to_jsonable({
            "backend": "torchjd", "backend_version": TORCHJD_VERSION,
            "population_size": self.population_size,
            "max_archive_size": self.max_archive_size,
            "learning_rate": self.learning_rate,
            "finite_difference_step": self.finite_difference_step,
            "gradient_batch_size": self.gradient_batch_size,
            "gradient_estimator": self.gradient_estimator,
            "gradient_neighbor_count": self.gradient_neighbor_count,
            "gradient_ridge": self.gradient_ridge,
            "gradient_normalization": self.gradient_normalization,
            "mgda_tolerance": self.mgda_tolerance,
            "mgda_max_iterations": self.mgda_max_iterations,
            "noise_std": self.noise_std,
        }))
        return data


def estimate_population_jacobians(
    population: np.ndarray,
    objectives: np.ndarray,
    *,
    neighbor_count: int | None = None,
    ridge: float = 1e-8,
) -> np.ndarray:
    """Estimate one local objective Jacobian per already-evaluated individual.

    Each fit uses objective and decision differences to neighboring population
    members.  It introduces no additional problem evaluations.
    """
    population = np.asarray(population, dtype=float)
    objectives = np.asarray(objectives, dtype=float)
    count, dimension = population.shape
    if objectives.shape[0] != count or count < 2:
        raise ValueError("Population Jacobians require at least two aligned samples.")
    if neighbor_count is not None and neighbor_count <= 0:
        raise ValueError("gradient_neighbor_count must be positive or None.")
    result = np.zeros((count, objectives.shape[1], dimension), dtype=float)
    for index in range(count):
        deltas = population - population[index]
        distances = np.linalg.norm(deltas, axis=1)
        order = np.argsort(distances)
        order = order[order != index]
        if neighbor_count is not None:
            order = order[:neighbor_count]
        design = deltas[order]
        responses = objectives[order] - objectives[index]
        weights = 1.0 / np.maximum(distances[order], 1e-12)
        weighted_design = design * np.sqrt(weights)[:, None]
        weighted_responses = responses * np.sqrt(weights)[:, None]
        normal = weighted_design.T @ weighted_design + ridge * np.eye(dimension)
        try:
            coefficients = np.linalg.solve(
                normal, weighted_design.T @ weighted_responses
            )
        except np.linalg.LinAlgError:
            coefficients = np.linalg.lstsq(
                weighted_design, weighted_responses, rcond=None
            )[0]
        result[index] = coefficients.T
    return result


def evaluate_objectives(problem: Any, solution: np.ndarray, objective_count: int) -> np.ndarray:
    values = np.asarray(problem.evaluate(solution), dtype=float).reshape(-1)
    if values.size != objective_count or not np.all(np.isfinite(values)):
        raise ValueError(f"Expected {objective_count} finite objectives.")
    return values


def finite_difference_jacobian(problem: Any, current: np.ndarray, objective_count: int,
                               rng: np.random.Generator, lower: np.ndarray, upper: np.ndarray,
                               step: float, batch_size: int | None
                               ) -> tuple[np.ndarray, int, list[dict[str, Any]]]:
    dimensions = np.arange(current.size)
    if batch_size is not None:
        if batch_size <= 0:
            raise ValueError("gradient_batch_size must be positive or None.")
        if batch_size < current.size:
            dimensions = np.sort(rng.choice(dimensions, size=batch_size, replace=False))
    jacobian = np.zeros((objective_count, current.size), dtype=float)
    samples = []
    evaluations = 0
    for dimension in dimensions:
        forward, backward = current.copy(), current.copy()
        forward[dimension] = min(upper[dimension], forward[dimension] + step)
        backward[dimension] = max(lower[dimension], backward[dimension] - step)
        denominator = forward[dimension] - backward[dimension]
        if denominator == 0.0:
            continue
        forward_values = evaluate_objectives(problem, forward, objective_count)
        backward_values = evaluate_objectives(problem, backward, objective_count)
        jacobian[:, dimension] = (forward_values - backward_values) / denominator
        samples.extend([
            {"solution": forward.tolist(), "objectives": forward_values.tolist()},
            {"solution": backward.tolist(), "objectives": backward_values.tolist()},
        ])
        evaluations += 2
    return jacobian, evaluations, samples


def normalize_gradients(jacobian: np.ndarray, objectives: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return jacobian
    norms = np.linalg.norm(jacobian, axis=1)
    if mode == "l2":
        scale = norms
    elif mode == "loss":
        scale = np.abs(objectives)
    else:
        scale = np.abs(objectives) * norms
    scale = np.where(scale > 1e-15, scale, 1.0)
    return jacobian / scale[:, None]
