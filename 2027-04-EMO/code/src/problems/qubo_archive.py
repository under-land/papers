"""A fixed QUBO loaded exclusively through the general instance archive API."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from .base import OptimizationProblem
from src.instance_archive import InstanceArchive


@dataclass
class QUBOFromInstanceArchive(OptimizationProblem):
    variable_type: ClassVar[str] = "binary"
    name: str = "qubo_from_instance_archive"
    dimension: int | None = None
    lower_bound: float = field(default=0.0, init=False)
    upper_bound: float = field(default=1.0, init=False)
    minimize: bool = field(default=True, init=False)
    archive: InstanceArchive | None = field(default=None, repr=False)
    instance_key: str = ""
    matrix_payload: str = "data.npy"
    qubo_matrix: np.ndarray = field(init=False, repr=False)
    variable_labels: list[int] = field(init=False)

    def __post_init__(self):
        if self.archive is None:
            raise ValueError("An instance archive is required; prepare the study instances first.")
        record = self.archive.describe(self.instance_key)
        matrix = np.asarray(self.archive.get_array(self.instance_key, self.matrix_payload), dtype=float)
        if (matrix.ndim != 2 or not matrix.shape[0] or matrix.shape[0] != matrix.shape[1]
                or not np.isfinite(matrix).all()):
            raise ValueError("Archived QUBOs must be nonempty finite square matrices.")
        if self.dimension is not None and matrix.shape != (self.dimension, self.dimension):
            raise ValueError("Archived QUBO dimension does not match the configuration.")
        self.dimension = matrix.shape[0]
        details = dict(record["metadata"])
        payload_metadata = details.pop("payload_metadata", {}).get(self.matrix_payload, {})
        self.variable_labels = payload_metadata.get("variable_labels", list(range(self.dimension)))
        if len(self.variable_labels) != self.dimension or len(set(self.variable_labels)) != self.dimension:
            raise ValueError("Invalid archived QUBO variable-label mapping.")
        self.qubo_matrix = matrix
        self.qubo_matrix.setflags(write=False)
        self.metadata = {**details, **payload_metadata, **self.metadata,
                         "matrix_sha256": record["payloads"][self.matrix_payload]["sha256"],
                         "objective_formula": "x.T @ Q @ x", "variable_type": "binary"}

    def sample_solution(self, rng):
        return rng.integers(0, 2, size=self.dimension)

    def evaluate(self, solution):
        candidate = np.asarray(solution)
        if candidate.shape != (self.dimension,) or not np.isin(candidate, [0, 1]).all():
            raise ValueError("Expected a binary vector matching the archived QUBO dimension.")
        candidate = candidate.astype(float)
        return float(candidate @ self.qubo_matrix @ candidate)

    def to_json(self):
        # The immutable archive is the source of truth; do not duplicate its
        # matrix or embed a machine-specific archive location in every run.
        return {**super().to_json(), "instance_key": self.instance_key,
                "matrix_payload": self.matrix_payload, "variable_labels": self.variable_labels}
