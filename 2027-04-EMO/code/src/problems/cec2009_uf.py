"""CEC 2009 UF problems backed by jMetalPy.

Alice presents the heterogeneous canonical decision boxes through a unit-cube
encoding.  Evaluation maps that encoding back to the bounds declared by
jMetalPy before calling its implementation.  This keeps continuous optimizer
and OBN distance semantics comparable across coordinates without copying the
benchmark equations into Alice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .base import MultiObjectiveProblem


_OBJECTIVE_COUNTS = {**{index: 2 for index in range(1, 8)}, **{index: 3 for index in range(8, 11)}}


@dataclass
class CEC2009UFProblem(MultiObjectiveProblem):
    """Any unconstrained CEC 2009 UF1--UF10 problem via jMetalPy.

    Decision vectors exposed to Alice lie in ``[0, 1]^dimension``.  They are
    affinely mapped to the benchmark's canonical, coordinate-specific bounds
    immediately before evaluation by jMetalPy.
    """

    name: str = "cec2009_uf1"
    dimension: int = 30
    lower_bound: float = 0.0
    upper_bound: float = 1.0
    objective_count: int = 2
    objectives_minimize: list[bool] = field(default_factory=list)
    problem_id: int = 1

    def __post_init__(self) -> None:
        if self.problem_id not in _OBJECTIVE_COUNTS:
            raise ValueError("CEC 2009 UF problem_id must be in 1..10.")
        if self.dimension < 3:
            raise ValueError("CEC 2009 UF problems require at least three variables.")
        expected_objectives = _OBJECTIVE_COUNTS[self.problem_id]
        if self.objective_count != expected_objectives:
            # The objective count is determined by the selected benchmark, not
            # an independently configurable experimental parameter.
            self.objective_count = expected_objectives
        self.name = f"cec2009_uf{self.problem_id}"
        upstream = self._upstream_problem()
        canonical_lower = [float(value) for value in upstream.lower_bound]
        canonical_upper = [float(value) for value in upstream.upper_bound]
        self.objective_names = [f"f{index + 1}" for index in range(expected_objectives)]
        self.objectives_minimize = [True] * expected_objectives
        self.metadata.update(
            {
                "suite": "CEC 2009 UF",
                "problem_id": self.problem_id,
                "implementation": "jMetalPy",
                "implementation_version": "1.9.0",
                "canonical_lower_bounds": canonical_lower,
                "canonical_upper_bounds": canonical_upper,
                "decision_encoding": "unit_cube_affine_to_canonical_bounds",
                "description_artifact": "cec2009_uf.md",
                "description_short": (
                    "UF is evaluated by jMetalPy after Alice maps its normalized "
                    "unit-cube coordinates to the canonical CEC 2009 domain."
                ),
            }
        )
        # UF5 is used by the two-objective fancy and fixed-reference
        # hypervolume analyses. These conservative finite bounds follow from
        # the canonical variable box and the UF5 penalty-term ranges.
        if self.problem_id == 5:
            self.metadata.update(
                {
                    "objective_lower_bounds": [0.0, 0.0],
                    "objective_upper_bounds": [21.2, 21.2],
                }
            )
        super().__post_init__()

    def _upstream_problem(self) -> Any:
        """Create the selected jMetalPy problem without retaining library state."""
        from jmetal.problem.multiobjective import uf

        problem_class = getattr(uf, f"UF{self.problem_id}")
        return problem_class(number_of_variables=self.dimension)

    def canonical_solution(self, solution: np.ndarray) -> np.ndarray:
        candidate = np.asarray(solution, dtype=float).reshape(-1)
        if candidate.size != self.dimension or not np.all(np.isfinite(candidate)):
            raise ValueError("UF candidate must be a finite vector of the configured dimension.")
        if np.any(candidate < self.lower_bound) or np.any(candidate > self.upper_bound):
            raise ValueError("UF candidate is outside Alice's unit-cube decision encoding.")
        lower = np.asarray(self.metadata["canonical_lower_bounds"], dtype=float)
        upper = np.asarray(self.metadata["canonical_upper_bounds"], dtype=float)
        return lower + candidate * (upper - lower)

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        from jmetal.core.solution import FloatSolution

        upstream = self._upstream_problem()
        evaluated = FloatSolution(
            upstream.lower_bound,
            upstream.upper_bound,
            upstream.number_of_objectives(),
            upstream.number_of_constraints(),
        )
        evaluated.variables = self.canonical_solution(solution).tolist()
        upstream.evaluate(evaluated)
        return np.asarray(evaluated.objectives, dtype=float)

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data["problem_id"] = self.problem_id
        return data
