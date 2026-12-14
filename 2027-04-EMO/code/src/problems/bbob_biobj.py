"""The official COCO bbob-biobj suite, without objective reimplementation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .base import MultiObjectiveProblem


COCO_BIOBJ_DIMENSIONS = (2, 3, 5, 10, 20, 40)
COCO_BIOBJ_FUNCTION_COUNTS = {"bbob-biobj": 55, "bbob-biobj-ext": 92}


@dataclass
class BBOBBiobjProblem(MultiObjectiveProblem):
    """A selected official COCO bbob-biobj function and instance.

    Unlike :class:`BBOBPairProblem`, this class does not compose IOH functions,
    transform decision vectors, or normalize objective values. The function
    pair, its instance construction, and evaluation all come from ``cocoex``.
    """

    name: str = "bbob_biobj"
    dimension: int = 10
    lower_bound: float = field(default=-100.0, init=False)
    upper_bound: float = field(default=100.0, init=False)
    objective_count: int = field(default=2, init=False)
    objectives_minimize: list[bool] = field(default_factory=lambda: [True, True])
    suite_name: str = "bbob-biobj"
    function_id: int = 1
    instance_id: int = 1

    def __post_init__(self) -> None:
        if self.suite_name not in COCO_BIOBJ_FUNCTION_COUNTS:
            raise ValueError("COCO suite_name must be bbob-biobj or bbob-biobj-ext.")
        maximum = COCO_BIOBJ_FUNCTION_COUNTS[self.suite_name]
        if self.function_id not in range(1, maximum + 1):
            raise ValueError(f"COCO {self.suite_name} function_id must be in 1..{maximum}.")
        if self.instance_id < 1:
            raise ValueError("COCO bbob-biobj instance_id must be positive.")
        if self.dimension not in COCO_BIOBJ_DIMENSIONS:
            raise ValueError(
                f"COCO bbob-biobj dimensions are {COCO_BIOBJ_DIMENSIONS}."
            )
        upstream = self._upstream_problem()
        lower = np.asarray(upstream.lower_bounds, dtype=float)
        upper = np.asarray(upstream.upper_bounds, dtype=float)
        if (
            lower.shape != (self.dimension,)
            or upper.shape != (self.dimension,)
            or not np.all(np.isfinite(lower))
            or not np.all(np.isfinite(upper))
            or not np.all(upper > lower)
            or not np.all(lower == lower[0])
            or not np.all(upper == upper[0])
        ):
            raise ValueError("COCO bbob-biobj bounds cannot use Alice's scalar box interface.")
        self.lower_bound = float(lower[0])
        self.upper_bound = float(upper[0])
        suite_slug = self.suite_name.replace("-", "_")
        self.name = f"{suite_slug}_f{self.function_id:02d}_i{self.instance_id:02d}_d{self.dimension}"
        self.objective_names = str(upstream.name).split("__")
        self.objectives_minimize = [True, True]
        self.metadata.update({
            "suite": self.suite_name,
            "implementation": "COCO coco-experiment",
            "implementation_version": self._coco_version(),
            "function_id": self.function_id,
            "instance_id": self.instance_id,
            "suite_problem_id": str(upstream.id),
            "suite_problem_name": str(upstream.name),
            "decision_region_of_interest": [self.lower_bound, self.upper_bound],
            "objective_scaling": "raw_coco_values",
        })
        super().__post_init__()

    @staticmethod
    def _coco_version() -> str:
        import cocoex

        return str(cocoex.__version__)

    def _upstream_problem(self) -> Any:
        if "_problem" not in self.__dict__:
            import cocoex

            suite = cocoex.Suite(
                self.suite_name,
                f"instances: {self.instance_id}",
                f"dimensions: {self.dimension} function_indices: {self.function_id}",
            )
            try:
                problem = suite.get_problem_by_function_dimension_instance(
                    self.function_id, self.dimension, self.instance_id
                )
                if problem is None or int(problem.number_of_objectives) != 2:
                    raise ValueError("COCO did not provide the requested bi-objective problem.")
            except BaseException:
                suite.free()
                raise
            self._suite = suite
            self._problem = problem
        return self._problem

    def close(self) -> None:
        """Release native COCO handles; the next evaluation reopens them."""
        problem = self.__dict__.pop("_problem", None)
        suite = self.__dict__.pop("_suite", None)
        if problem is not None:
            problem.free()
        if suite is not None:
            suite.free()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_problem", None)
        state.pop("_suite", None)
        return state

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        candidate = np.asarray(solution, dtype=float).reshape(-1)
        if candidate.size != self.dimension or not np.all(np.isfinite(candidate)):
            raise ValueError("COCO bi-objective candidate must be a finite vector of the configured dimension.")
        if np.any(candidate < self.lower_bound) or np.any(candidate > self.upper_bound):
            raise ValueError("COCO bi-objective candidate is outside the region of interest.")
        return np.asarray(self._upstream_problem()(candidate), dtype=float)

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data.update({"suite_name": self.suite_name, "function_id": self.function_id, "instance_id": self.instance_id})
        return data
