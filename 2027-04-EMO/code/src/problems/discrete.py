from __future__ import annotations

from dataclasses import dataclass, field
from math import erf, sqrt
from typing import Any, ClassVar

import numpy as np

from .base import MultiObjectiveProblem, OptimizationProblem


@dataclass
class RandomQUBOProblem(OptimizationProblem):
    """Minimize sum(i < j) Q[i, j] x[i] x[j] over binary strings.

    Only the strict upper triangle is sampled, independently from N(0, weight_std²).
    The lower triangle and diagonal stay zero; interactions are counted once.
    """

    variable_type: ClassVar[str] = "binary"
    name: str = "random_qubo"
    dimension: int = 20
    seed: int = 0
    weight_std: float = 1.0
    lower_bound: float = 0.0
    upper_bound: float = 1.0
    minimize: bool = True
    qubo_matrix: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if (
            isinstance(self.dimension, (bool, np.bool_))
            or not isinstance(self.dimension, (int, np.integer))
            or self.dimension <= 0
        ):
            raise ValueError("dimension must be a positive integer.")
        if not np.isfinite(self.weight_std) or self.weight_std < 0.0:
            raise ValueError("weight_std must be finite and non-negative.")
        rng = np.random.default_rng(self.seed)
        self.qubo_matrix = np.zeros((self.dimension, self.dimension), dtype=float)
        upper = np.triu_indices(self.dimension, k=1)
        self.qubo_matrix[upper] = rng.normal(0.0, self.weight_std, size=len(upper[0]))
        self.metadata.update({
            "variable_type": self.variable_type,
            "seed": self.seed,
            "weight_distribution": "normal",
            "weight_mean": 0.0,
            "weight_std": self.weight_std,
            "matrix_convention": "strict_upper_triangular_zero_diagonal",
            "objective_formula": "sum_{i<j} Q[i,j] * x[i] * x[j]",
        })

    def sample_solution(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, 2, size=self.dimension)

    def evaluate(self, solution: Any) -> float:
        candidate = np.asarray(solution).reshape(-1)
        if candidate.size != self.dimension:
            raise ValueError(f"Expected {self.dimension} binary values, got {candidate.size}.")
        if not np.all(np.isin(candidate, [0, 1])):
            raise ValueError("Random QUBO solutions must contain only 0 and 1.")
        candidate = candidate.astype(float)
        return float(candidate @ self.qubo_matrix @ candidate)

    def to_json(self) -> dict[str, Any]:
        return {**super().to_json(), "variable_type": self.variable_type,
                "seed": self.seed, "weight_std": self.weight_std,
                "qubo_matrix": self.qubo_matrix.tolist()}


@dataclass
class BinaryOneMaxProblem(OptimizationProblem):
    variable_type: ClassVar[str] = "binary"
    name: str = "binary_one_max"
    dimension: int = 6
    lower_bound: float = 0.0
    upper_bound: float = 1.0
    minimize: bool = False

    def sample_solution(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, 2, size=self.dimension)

    def evaluate(self, solution: Any) -> float:
        candidate = np.asarray(solution, dtype=int).reshape(-1)
        if candidate.size != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} binary values, got {candidate.size}."
            )
        candidate = np.clip(candidate, 0, 1)
        return float(np.sum(candidate))

    def best_solution(self) -> list[int]:
        return [1 for _ in range(self.dimension)]

    def best_result(self) -> float:
        return float(self.dimension)


@dataclass
class BinaryTwoPeaksProblem(OptimizationProblem):
    variable_type: ClassVar[str] = "binary"
    name: str = "binary_two_peaks"
    dimension: int = 6
    lower_bound: float = 0.0
    upper_bound: float = 1.0
    minimize: bool = False

    def sample_solution(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, 2, size=self.dimension)

    def evaluate(self, solution: Any) -> float:
        candidate = np.asarray(solution, dtype=int).reshape(-1)
        if candidate.size != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} binary values, got {candidate.size}."
            )
        candidate = np.clip(candidate, 0, 1)
        ones = int(np.sum(candidate))
        zeros = self.dimension - ones
        return float(max(ones, zeros))

    def best_solution(self) -> list[list[int]]:
        return [
            [0 for _ in range(self.dimension)],
            [1 for _ in range(self.dimension)],
        ]

    def best_result(self) -> float:
        return float(self.dimension)


@dataclass
class NKLandscapeProblem(OptimizationProblem):
    """Deterministic binary NK fitness landscape with circular neighborhoods."""

    variable_type: ClassVar[str] = "binary"

    name: str = "nk_landscape"
    dimension: int = 18
    epistasis_k: int = 4
    seed: int = 0
    lower_bound: float = 0.0
    upper_bound: float = 1.0
    minimize: bool = False

    def __post_init__(self) -> None:
        if self.dimension <= 0:
            raise ValueError("dimension must be positive.")
        if self.epistasis_k < 0:
            raise ValueError("epistasis_k must be non-negative.")
        if self.epistasis_k >= self.dimension:
            raise ValueError("epistasis_k must be smaller than dimension.")
        rng = np.random.default_rng(self.seed)
        self._neighborhoods = [
            [(locus + offset) % self.dimension for offset in range(self.epistasis_k + 1)]
            for locus in range(self.dimension)
        ]
        self._tables = rng.random(
            size=(self.dimension, 2 ** (self.epistasis_k + 1))
        )
        self.metadata.update(
            {
                "epistasis_k": self.epistasis_k,
                "seed": self.seed,
                "neighborhood": "circular_adjacent",
                "contribution_table_shape": list(self._tables.shape),
            }
        )

    def sample_solution(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, 2, size=self.dimension)

    def evaluate(self, solution: Any) -> float:
        candidate = np.asarray(solution, dtype=int).reshape(-1)
        if candidate.size != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} binary values, got {candidate.size}."
            )
        candidate = np.clip(candidate, 0, 1)
        total = 0.0
        for locus, neighborhood in enumerate(self._neighborhoods):
            table_index = 0
            for bit in candidate[neighborhood]:
                table_index = (table_index << 1) | int(bit)
            total += float(self._tables[locus, table_index])
        return total / float(self.dimension)

    def best_solution(self) -> list[int] | None:
        if self.dimension > 20:
            return None
        best_candidate, _ = self._exact_best()
        return best_candidate.tolist()

    def best_result(self) -> float | None:
        if self.dimension > 20:
            return None
        _, best_value = self._exact_best()
        return best_value

    def _exact_best(self) -> tuple[np.ndarray, float]:
        best_candidate = np.zeros(self.dimension, dtype=int)
        best_value = -np.inf
        for encoded in range(2 ** self.dimension):
            candidate = np.array(
                [(encoded >> bit) & 1 for bit in range(self.dimension)],
                dtype=int,
            )
            value = self.evaluate(candidate)
            if value > best_value:
                best_value = value
                best_candidate = candidate
        return best_candidate, float(best_value)

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data.update(
            {
                "epistasis_k": self.epistasis_k,
                "seed": self.seed,
                "neighborhood": "circular_adjacent",
                "contribution_tables": self._tables.tolist(),
            }
        )
        return data


@dataclass
class RhoMNKLandscapeProblem(MultiObjectiveProblem):
    """Correlated multi-objective binary NK landscape from the rho-MNK family."""

    name: str = "rho_mnk_landscape"
    dimension: int = 18
    objective_count: int = 2
    epistasis_k: int = 4
    rho: float = 0.0
    seed: int = 0
    lower_bound: float = 0.0
    upper_bound: float = 1.0

    def __post_init__(self) -> None:
        if self.dimension <= 0:
            raise ValueError("dimension must be positive.")
        if self.objective_count <= 1:
            raise ValueError("rho-MNK requires at least two objectives.")
        if self.epistasis_k < 0:
            raise ValueError("epistasis_k must be non-negative.")
        if self.epistasis_k >= self.dimension:
            raise ValueError("epistasis_k must be smaller than dimension.")
        lower_rho = -1.0 / float(self.objective_count - 1)
        if not lower_rho <= self.rho <= 1.0:
            raise ValueError(
                f"rho must be in [{lower_rho}, 1.0] for "
                f"{self.objective_count} objectives."
            )
        if not self.objective_names:
            self.objective_names = [
                f"f{index + 1}" for index in range(self.objective_count)
            ]
        if not self.objectives_minimize:
            self.objectives_minimize = [False for _ in range(self.objective_count)]
        super().__post_init__()

        rng = np.random.default_rng(self.seed)
        self.variable_type = "binary"
        self._neighborhoods = [
            [(locus + offset) % self.dimension for offset in range(self.epistasis_k + 1)]
            for locus in range(self.dimension)
        ]
        table_count = self.dimension * (2 ** (self.epistasis_k + 1))
        correlation = np.full(
            (self.objective_count, self.objective_count),
            self.rho,
            dtype=float,
        )
        np.fill_diagonal(correlation, 1.0)
        cholesky = np.linalg.cholesky(correlation)
        normals = rng.normal(size=(table_count, self.objective_count)) @ cholesky.T
        uniforms = normal_cdf(normals)
        self._tables = uniforms.reshape(
            self.dimension,
            2 ** (self.epistasis_k + 1),
            self.objective_count,
        )
        self.metadata.update(
            {
                "epistasis_k": self.epistasis_k,
                "rho": self.rho,
                "seed": self.seed,
                "variable_type": self.variable_type,
                "objective_lower_bounds": [0.0 for _ in range(self.objective_count)],
                "objective_upper_bounds": [1.0 for _ in range(self.objective_count)],
                "neighborhood": "circular_adjacent",
                "contribution_table_shape": list(self._tables.shape),
                "contribution_generation": (
                    "Equicorrelated normal samples transformed through the "
                    "standard normal CDF to [0, 1] contribution tables."
                ),
            }
        )

    def sample_solution(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, 2, size=self.dimension)

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        candidate = np.asarray(solution, dtype=int).reshape(-1)
        if candidate.size != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} binary values, got {candidate.size}."
            )
        candidate = np.clip(candidate, 0, 1)
        total = np.zeros(self.objective_count, dtype=float)
        for locus, neighborhood in enumerate(self._neighborhoods):
            table_index = 0
            for bit in candidate[neighborhood]:
                table_index = (table_index << 1) | int(bit)
            total += self._tables[locus, table_index]
        return total / float(self.dimension)

    def evaluate(self, solution: Any) -> np.ndarray:
        return self.objectives(np.asarray(solution, dtype=int))

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data.update(
            {
                "epistasis_k": self.epistasis_k,
                "rho": self.rho,
                "seed": self.seed,
                "variable_type": self.variable_type,
                "objective_lower_bounds": [0.0 for _ in range(self.objective_count)],
                "objective_upper_bounds": [1.0 for _ in range(self.objective_count)],
                "neighborhood": "circular_adjacent",
                "contribution_tables": self._tables.tolist(),
            }
        )
        return data


def normal_cdf(values: np.ndarray) -> np.ndarray:
    vectorized_erf = np.vectorize(erf)
    return 0.5 * (1.0 + vectorized_erf(values / sqrt(2.0)))
