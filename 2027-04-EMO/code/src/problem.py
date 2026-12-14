from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .problems import *  # noqa: F403
from .problems import SphereProblem
from .problems.base import JsonDict, OptimizationProblem as BaseOptimizationProblem


ObjectiveFunction = Callable[[np.ndarray], float]


@dataclass
class OptimizationProblem(BaseOptimizationProblem):
    """Compatibility class for run pickles created before src.problems existed."""

    objective_function: ObjectiveFunction | None = None

    def evaluate(self, solution: Any) -> float:
        if self.objective_function is None:
            return super().evaluate(solution)
        return float(self.objective_function(np.asarray(solution, dtype=float)))

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data["objective_function"] = getattr(
            self.objective_function,
            "__name__",
            repr(self.objective_function),
        )
        return data


def sphere(solution: Any) -> float:
    return SphereProblem(dimension=len(solution)).evaluate(solution)


def sphere_problem(dimension: int = 5) -> SphereProblem:
    return SphereProblem(dimension=dimension)
