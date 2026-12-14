"""Portable evaluator for unconstrained, type-0 DBMOPP instance artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt
from typing import Any

import numpy as np

from .base import MultiObjectiveProblem


@dataclass
class DBMOPPProblem(MultiObjectiveProblem):
    """Evaluate a pinned DESDEO-generated DBMOPP instance without DESDEO at run time.

    Only unconstrained, no-neutrality, no-discontinuity, type-0 instances are
    supported. The artifact contains the generated attractor positions and
    objective rescaling, which fully determine objectives in this subset.
    """

    name: str = "dbmopp"
    dimension: int = 2
    lower_bound: float = -1.0
    upper_bound: float = 1.0
    objective_count: int = 2
    objectives_minimize: list[bool] = field(default_factory=lambda: [True, True])
    instance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.instance:
            raise ValueError("DBMOPPProblem requires a generated instance artifact.")
        if self.instance.get("schema") != "alice.dbmopp.type0.v1":
            raise ValueError("Unsupported DBMOPP instance artifact schema.")
        parameters = self.instance.get("parameters") or {}
        if any(
            parameters.get(key) != value
            for key, value in (
                ("pareto_set_type", 0),
                ("constraint_type", 0),
                ("ndo", 0),
                ("prop_neutral", 0.0),
                ("prop_constraint_checker", 0.0),
                ("vary_sol_density", False),
                ("vary_objective_scales", False),
                ("ngp", 1),
                ("k", 2),
            )
        ):
            raise ValueError("DBMOPP artifact uses unsupported problem features.")
        self.dimension = int(parameters["n"])
        self.objective_count = int(parameters["k"])
        self.objective_names = [f"f{index + 1}" for index in range(self.objective_count)]
        self.objectives_minimize = [True] * self.objective_count
        self._attractors = [np.asarray(rows, dtype=float) for rows in self.instance["attractors"]]
        if len(self._attractors) != self.objective_count or any(
            rows.ndim != 2
            or rows.shape[0] == 0
            or rows.shape[1] != 2
            or not np.all(np.isfinite(rows))
            or np.any(rows < -1.0)
            or np.any(rows > 1.0)
            for rows in self._attractors
        ):
            raise ValueError("DBMOPP artifact has invalid attractor locations.")
        self._pi1 = np.asarray(self.instance.get("pi1", []), dtype=bool)
        self._pi2 = np.asarray(self.instance.get("pi2", []), dtype=bool)
        if self.dimension > 2 and (
            self._pi1.size != self.dimension
            or self._pi2.size != self.dimension
            or not self._pi1.any()
            or not self._pi2.any()
            or np.any(self._pi1 & self._pi2)
            or not np.all(self._pi1 | self._pi2)
        ):
            raise ValueError("DBMOPP artifact has invalid projection masks.")
        self._scale = float(self.instance["rescale_multiplier"])
        self._offset = float(self.instance["rescale_constant"])
        if not np.isfinite(self._scale) or self._scale <= 0 or not np.isfinite(self._offset):
            raise ValueError("DBMOPP artifact has invalid objective rescaling.")
        self.metadata.update(
            {
                "generator": self.instance["generator"],
                "instance_seed": self.instance["seed"],
                "objective_lower_bounds": [self._offset] * self.objective_count,
                "objective_upper_bounds": [
                    self._offset + self._scale * sqrt(8.0)
                ] * self.objective_count,
            }
        )
        super().__post_init__()

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        candidate = np.asarray(solution, dtype=float).reshape(-1)
        if candidate.size != self.dimension or not np.all(np.isfinite(candidate)):
            raise ValueError("DBMOPP candidate must be a finite vector of the configured dimension.")
        if np.any(candidate < -1.0) or np.any(candidate > 1.0):
            raise ValueError("DBMOPP candidate must lie in [-1, 1]^n.")
        if self.dimension == 2:
            point = candidate
        else:
            point = np.array(
                [np.mean(candidate[self._pi1]), np.mean(candidate[self._pi2])],
                dtype=float,
            )
        return np.asarray(
            [np.min(np.linalg.norm(rows - point, axis=1)) for rows in self._attractors],
            dtype=float,
        ) * self._scale + self._offset

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data["instance"] = self.instance
        return data
