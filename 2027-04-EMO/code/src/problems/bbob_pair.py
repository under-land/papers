"""Bi-objective compositions of fixed IOH BBOB instances."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .base import MultiObjectiveProblem


@dataclass
class BBOBPairProblem(MultiObjectiveProblem):
    """Apply separate affine decision maps before two BBOB evaluations.

    Signed-permutation matrices preserve the box; offsets of at most one keep
    transformed points inside IOH's [-5, 5] domain when x is in [-4, 4].
    Each objective's optimum gap is mapped monotonically into [0, 1), making
    (1, 1) a fixed hypervolume reference without changing Pareto dominance.
    """

    name: str = "bbob_pair"
    dimension: int = 8
    lower_bound: float = -4.0
    upper_bound: float = 4.0
    objective_count: int = 2
    objectives_minimize: list[bool] = field(default_factory=lambda: [True, True])
    function_ids: tuple[int, int] = (1, 3)
    instance_ids: tuple[int, int] = (1, 1)
    transform_seeds: tuple[int, int] = (1, 2)

    def _ioh_functions(self) -> list[Any]:
        # IOH's C++ problem handles cannot be pickled. Recreate them after a
        # stored experiment is loaded; the IDs and dimension are persistent.
        if "_functions" not in self.__dict__:
            import ioh

            self._functions = [
                ioh.get_problem(int(fid), int(instance), self.dimension, ioh.ProblemClass.REAL)
                for fid, instance in zip(self.function_ids, self.instance_ids)
            ]
        return self._functions

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_functions", None)
        return state

    def __post_init__(self) -> None:
        import ioh

        if self.dimension < 2 or len(self.function_ids) != 2 or len(self.transform_seeds) != 2:
            raise ValueError("A BBOB pair requires two functions and transforms, with dimension >= 2.")
        if len(self.instance_ids) != 2 or any(not 1 <= int(fid) <= 24 for fid in self.function_ids):
            raise ValueError("BBOB function IDs must be in 1..24 and have two instance IDs.")
        self._functions = [
            ioh.get_problem(int(fid), int(instance), self.dimension, ioh.ProblemClass.REAL)
            for fid, instance in zip(self.function_ids, self.instance_ids)
        ]
        self._maps = []
        self._offsets = []
        self._optima = [float(function.optimum.y) for function in self._functions]
        self._scales = []
        for objective_index, seed in enumerate(self.transform_seeds):
            rng = np.random.default_rng(int(seed))
            permutation = rng.permutation(self.dimension)
            signs = rng.choice(np.array([-1.0, 1.0]), size=self.dimension)
            matrix = np.zeros((self.dimension, self.dimension))
            matrix[np.arange(self.dimension), permutation] = signs
            offset = rng.uniform(-0.8, 0.8, self.dimension)
            self._maps.append(matrix)
            self._offsets.append(offset)
            # A fixed, seed-derived calibration sample sets a meaningful
            # numerical scale; it is not an optimizer evaluation.
            samples = rng.uniform(self.lower_bound, self.upper_bound, (64, self.dimension))
            gaps = [
                max(0.0, float(self._functions[objective_index]((matrix @ x + offset).tolist())) - self._optima[objective_index])
                for x in samples
            ]
            self._scales.append(max(float(np.median(gaps)), 1e-12))
        self.objective_names = [str(function.meta_data.name) for function in self._functions]
        self.metadata.update({
            "function_ids": list(self.function_ids),
            "instance_ids": list(self.instance_ids),
            "transform_seeds": list(self.transform_seeds),
            "transform_matrices": [matrix.tolist() for matrix in self._maps],
            "transform_offsets": [offset.tolist() for offset in self._offsets],
            "objective_optima": self._optima,
            "objective_gap_scales": self._scales,
            "objective_lower_bounds": [0.0, 0.0],
            "objective_upper_bounds": [1.0, 1.0],
        })
        super().__post_init__()

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        candidate = np.asarray(solution, dtype=float).reshape(-1)
        if candidate.size != self.dimension or not np.all(np.isfinite(candidate)):
            raise ValueError("BBOB-pair candidate must be a finite vector of the configured dimension.")
        if np.any(candidate < self.lower_bound) or np.any(candidate > self.upper_bound):
            raise ValueError("BBOB-pair candidate is outside the configured decision box.")
        values = []
        for function, matrix, offset, optimum, scale in zip(
            self._ioh_functions(), self._maps, self._offsets, self._optima, self._scales
        ):
            gap = max(0.0, float(function((matrix @ candidate + offset).tolist())) - optimum)
            values.append(gap / (gap + scale))
        return np.asarray(values)

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data.update({
            "function_ids": list(self.function_ids),
            "instance_ids": list(self.instance_ids),
            "transform_seeds": list(self.transform_seeds),
        })
        return data
