"""Direct Max-3SAT on the declared DIMACS variables of an archived formula."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from src.instance_archive import InstanceArchive
from .base import OptimizationProblem
from .qubo_dataset import read_dimacs_3sat


@dataclass
class Max3SATProblem(OptimizationProblem):
    variable_type: ClassVar[str] = "binary"
    name: str = "max3sat"
    dimension: int | None = None
    lower_bound: float = field(default=0.0, init=False)
    upper_bound: float = field(default=1.0, init=False)
    minimize: bool = field(default=False, init=False)
    archive: InstanceArchive | None = field(default=None, repr=False)
    instance_key: str = ""
    formula_payload: str = "formula.cnf"

    def __post_init__(self):
        if self.archive is None:
            raise ValueError("An instance archive is required.")
        clauses, variables = read_dimacs_3sat(
            self.archive.get_bytes(self.instance_key, self.formula_payload).decode("ascii"))
        if self.dimension is not None and self.dimension != variables:
            raise ValueError("Archived formula dimension does not match the configuration.")
        self.dimension = variables
        self._clauses = np.asarray(clauses, dtype=int)
        self._indexes = np.abs(self._clauses) - 1
        self._signs = self._clauses > 0
        record = self.archive.describe(self.instance_key)
        self.metadata = {**self.metadata, "num_clauses": len(clauses),
                         "formula_sha256": record["payloads"][self.formula_payload]["sha256"],
                         "objective_formula": "number of satisfied clauses", "variable_type": "binary"}

    def sample_solution(self, rng):
        return rng.integers(0, 2, size=self.dimension)

    def evaluate(self, solution):
        candidate = np.asarray(solution)
        if candidate.shape != (self.dimension,) or not np.isin(candidate, [0, 1]).all():
            raise ValueError("Expected a binary vector matching the declared SAT dimension.")
        return float(np.count_nonzero(np.any(candidate[self._indexes] == self._signs, axis=1)))

    def to_json(self):
        return {**super().to_json(), "instance_key": self.instance_key,
                "formula_payload": self.formula_payload, "variable_labels": list(range(1, self.dimension + 1))}
