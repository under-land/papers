from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from src.experiment import JsonDict, to_jsonable

from .base import OptimizationProblem


PopulationFitness = Callable[[OptimizationProblem, np.ndarray], float]


class PopulationProblem(OptimizationProblem):
    """Decorate a scalar problem so each solution is a population of solutions."""

    class fitness:
        """Predefined population-level fitness functions."""

        @staticmethod
        def best(problem: OptimizationProblem, population: np.ndarray) -> float:
            """Return the best base-problem fitness reached by the population."""

            values = [
                float(problem.evaluate(candidate))
                for candidate in np.asarray(population, dtype=float)
            ]
            if not values:
                raise ValueError("population must contain at least one candidate.")
            if bool(getattr(problem, "minimize", True)):
                return min(values)
            return max(values)

    def __init__(
        self,
        problem: OptimizationProblem,
        population_size: int,
        fitness: PopulationFitness | None = None,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if population_size <= 0:
            raise ValueError("population_size must be positive.")
        objective_count = int(getattr(problem, "objective_count", 1))
        if objective_count != 1:
            raise ValueError("PopulationProblem currently supports scalar problems only.")
        if not hasattr(problem, "sample_solution"):
            raise TypeError("problem must expose sample_solution(rng).")
        if not hasattr(problem, "evaluate"):
            raise TypeError("problem must expose evaluate(solution).")

        self.problem = problem
        self.population_size = int(population_size)
        self.population_fitness = fitness or PopulationProblem.fitness.best
        base_dimension = int(getattr(problem, "dimension"))
        self.candidate_dimension = base_dimension

        super().__init__(
            name=name or f"population_{problem.name}",
            dimension=self.population_size * base_dimension,
            lower_bound=getattr(problem, "lower_bound", -5.0),
            upper_bound=getattr(problem, "upper_bound", 5.0),
            minimize=bool(getattr(problem, "minimize", True)),
            metadata=metadata or {},
        )

    def sample_solution(self, rng: np.random.Generator) -> np.ndarray:
        return np.vstack(
            [
                np.asarray(self.problem.sample_solution(rng), dtype=float).reshape(-1)
                for _ in range(self.population_size)
            ]
        )

    def evaluate(self, solution: Any) -> float:
        population = self.population_from_solution(solution)
        return float(self.population_fitness(self.problem, population))

    def population_from_solution(self, solution: Any) -> np.ndarray:
        array = np.asarray(solution, dtype=float)
        expected_size = self.population_size * self.candidate_dimension
        if array.size != expected_size:
            raise ValueError(
                "Expected population solution with "
                f"{self.population_size} candidates of dimension "
                f"{self.candidate_dimension}, got {array.size} values."
            )
        return array.reshape(self.population_size, self.candidate_dimension)

    def best_solution(self) -> np.ndarray | None:
        best = self.problem.best_solution()
        if best is None:
            return None
        candidate = np.asarray(best, dtype=float).reshape(-1)
        if candidate.size != self.candidate_dimension:
            return None
        return np.vstack([candidate.copy() for _ in range(self.population_size)])

    def best_result(self) -> float | None:
        result = self.problem.best_result()
        if result is None:
            return None
        return float(result)

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data.update(
            to_jsonable(
                {
                    "decorated_problem": (
                        self.problem.to_json()
                        if hasattr(self.problem, "to_json")
                        else repr(self.problem)
                    ),
                    "population_size": self.population_size,
                    "candidate_dimension": self.candidate_dimension,
                    "population_shape": [
                        self.population_size,
                        self.candidate_dimension,
                    ],
                    "fitness": fitness_name(self.population_fitness),
                }
            )
        )
        return data

    def to_ioh_metadata(self) -> JsonDict:
        data = super().to_ioh_metadata()
        data.update(
            to_jsonable(
                {
                    "decorated_problem_name": self.problem.name,
                    "decorated_problem_dimension": self.candidate_dimension,
                    "population_size": self.population_size,
                    "population_shape": [
                        self.population_size,
                        self.candidate_dimension,
                    ],
                    "fitness": fitness_name(self.population_fitness),
                }
            )
        )
        return data


def fitness_name(fitness: PopulationFitness) -> str:
    module = getattr(fitness, "__module__", "")
    qualname = getattr(fitness, "__qualname__", repr(fitness))
    if module:
        return f"{module}.{qualname}"
    return qualname
