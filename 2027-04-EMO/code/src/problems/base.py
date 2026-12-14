from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.experiment import JsonDict, to_jsonable


@dataclass
class OptimizationProblem:
    name: str
    dimension: int
    lower_bound: float = -5.0
    upper_bound: float = 5.0
    minimize: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def sample_solution(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.lower_bound, self.upper_bound, size=self.dimension)

    def evaluate(self, solution: Any) -> float:
        raise NotImplementedError("OptimizationProblem subclasses must implement evaluate().")

    def best_solution(self) -> Any:
        return None

    def best_result(self) -> float | None:
        return None

    def to_json(self) -> JsonDict:
        return to_jsonable(
            {
                "class": f"{type(self).__module__}.{type(self).__qualname__}",
                "name": self.name,
                "dimension": self.dimension,
                "lower_bound": self.lower_bound,
                "upper_bound": self.upper_bound,
                "minimize": self.minimize,
                "metadata": self.metadata,
            }
        )

    def to_ioh_metadata(self) -> JsonDict:
        return to_jsonable(
            {
                "name": self.name,
                "dimension": self.dimension,
                "optimization_type": "min" if self.minimize else "max",
                "bounds": [self.lower_bound, self.upper_bound],
            }
        )


@dataclass
class MultiObjectiveProblem(OptimizationProblem):
    objective_count: int = 2
    objective_names: list[str] = field(default_factory=list)
    objectives_minimize: list[bool] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.objective_count <= 0:
            raise ValueError("objective_count must be positive.")
        if not self.objective_names:
            self.objective_names = [
                f"f{index + 1}" for index in range(self.objective_count)
            ]
        if len(self.objective_names) != self.objective_count:
            raise ValueError("objective_names must match objective_count.")
        if not self.objectives_minimize:
            self.objectives_minimize = [True for _ in range(self.objective_count)]
        if len(self.objectives_minimize) != self.objective_count:
            raise ValueError("objectives_minimize must match objective_count.")
        self.minimize = all(self.objectives_minimize)

    def evaluate(self, solution: Any) -> np.ndarray:
        values = np.asarray(
            self.objectives(np.asarray(solution, dtype=float)),
            dtype=float,
        ).reshape(-1)
        if values.size != self.objective_count:
            raise ValueError(
                f"Expected {self.objective_count} objectives, got {values.size}."
            )
        return values

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def best_result(self) -> list[float] | None:
        return None

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data["multi_objective"] = True
        data["objective_count"] = self.objective_count
        data["objective_names"] = self.objective_names
        data["objectives_minimize"] = self.objectives_minimize
        return data

    def to_ioh_metadata(self) -> JsonDict:
        data = super().to_ioh_metadata()
        data["objective_count"] = self.objective_count
        data["objective_names"] = self.objective_names
        data["objectives_minimize"] = self.objectives_minimize
        return data


@dataclass
class FunctionProblem(OptimizationProblem):
    objective_function_name: str = ""

    def evaluate(self, solution: Any) -> float:
        return float(self.objective(np.asarray(solution, dtype=float)))

    def objective(self, solution: np.ndarray) -> float:
        raise NotImplementedError

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data["objective_function"] = self.objective_function_name or type(self).__name__
        return data
