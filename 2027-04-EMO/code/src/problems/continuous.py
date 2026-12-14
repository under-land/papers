from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .base import FunctionProblem, MultiObjectiveProblem


@dataclass
class SphereProblem(FunctionProblem):
    name: str = "sphere"
    dimension: int = 5
    lower_bound: float = -5.0
    upper_bound: float = 5.0
    minimize: bool = True
    objective_function_name: str = "sphere"

    def objective(self, solution: np.ndarray) -> float:
        return float(np.sum(solution * solution))

    def best_solution(self) -> list[float]:
        return [0.0 for _ in range(self.dimension)]

    def best_result(self) -> float:
        return 0.0


@dataclass
class BohachevskyProblem(FunctionProblem):
    name: str = "bohachevsky"
    dimension: int = 2
    lower_bound: float = -100.0
    upper_bound: float = 100.0
    minimize: bool = True
    objective_function_name: str = "bohachevsky"

    def objective(self, solution: np.ndarray) -> float:
        total = 0.0
        for x_i, x_next in zip(solution[:-1], solution[1:]):
            total += (
                x_i**2
                + 2.0 * x_next**2
                - 0.3 * math.cos(3.0 * math.pi * x_i)
                - 0.4 * math.cos(4.0 * math.pi * x_next)
                + 0.7
            )
        return total

    def best_solution(self) -> list[float]:
        return [0.0 for _ in range(self.dimension)]

    def best_result(self) -> float:
        return 0.0


@dataclass
class NormalizedBohachevskyProblem(BohachevskyProblem):
    name: str = "normalized_bohachevsky"
    objective_function_name: str = "normalized_bohachevsky"

    def objective(self, solution: np.ndarray) -> float:
        return super().objective(solution) / 50000.0


@dataclass
class H1Problem(FunctionProblem):
    name: str = "h1"
    dimension: int = 2
    lower_bound: float = -100.0
    upper_bound: float = 100.0
    minimize: bool = False
    objective_function_name: str = "h1"

    def objective(self, solution: np.ndarray) -> float:
        x_0, x_1 = solution[0], solution[1]
        numerator = math.sin(x_0 - x_1 / 8.0) ** 2 + math.sin(x_1 + x_0 / 8.0) ** 2
        denominator = math.sqrt((x_0 - 8.6998) ** 2 + (x_1 - 6.7665) ** 2) + 1.0
        return numerator / denominator

    def best_solution(self) -> list[float]:
        return [8.6998, 6.7665]

    def best_result(self) -> float:
        return 2.0


@dataclass
class NormalizedH1Problem(H1Problem):
    name: str = "normalized_h1"
    objective_function_name: str = "normalized_h1"

    def objective(self, solution: np.ndarray) -> float:
        return super().objective(solution) / 2.0


@dataclass
class SchafferProblem(FunctionProblem):
    name: str = "schaffer"
    dimension: int = 2
    lower_bound: float = -100.0
    upper_bound: float = 100.0
    minimize: bool = True
    objective_function_name: str = "schaffer"

    def objective(self, solution: np.ndarray) -> float:
        total = 0.0
        for x_i, x_next in zip(solution[:-1], solution[1:]):
            squared_sum = x_i**2 + x_next**2
            total += squared_sum**0.25 * (
                math.sin(50.0 * squared_sum**0.1) ** 2 + 1.0
            )
        return total

    def best_solution(self) -> list[float]:
        return [0.0 for _ in range(self.dimension)]

    def best_result(self) -> float:
        return 0.0


@dataclass
class NormalizedSchafferProblem(SchafferProblem):
    name: str = "normalized_schaffer"
    objective_function_name: str = "normalized_schaffer"

    def objective(self, solution: np.ndarray) -> float:
        return super().objective(solution) / 120.0


@dataclass
class RastriginProblem(FunctionProblem):
    name: str = "rastrigin"
    dimension: int = 5
    lower_bound: float = -5.12
    upper_bound: float = 5.12
    minimize: bool = True
    objective_function_name: str = "rastrigin"

    def objective(self, solution: np.ndarray) -> float:
        return float(
            10.0 * self.dimension
            + np.sum(solution * solution - 10.0 * np.cos(2.0 * math.pi * solution))
        )

    def best_solution(self) -> list[float]:
        return [0.0 for _ in range(self.dimension)]

    def best_result(self) -> float:
        return 0.0


@dataclass
class NormalizedRastriginProblem(RastriginProblem):
    name: str = "normalized_rastrigin"
    objective_function_name: str = "normalized_rastrigin"

    def objective(self, solution: np.ndarray) -> float:
        return super().objective(solution) / 200.0


@dataclass
class RosenbrockProblem(FunctionProblem):
    name: str = "rosenbrock"
    dimension: int = 5
    lower_bound: float = -100.0
    upper_bound: float = 100.0
    minimize: bool = True
    objective_function_name: str = "rosenbrock"

    def objective(self, solution: np.ndarray) -> float:
        return float(
            np.sum(
                100.0 * (solution[1:] - solution[:-1] ** 2) ** 2
                + (1.0 - solution[:-1]) ** 2
            )
        )

    def best_solution(self) -> list[float]:
        return [1.0 for _ in range(self.dimension)]

    def best_result(self) -> float:
        return 0.0


@dataclass
class SchwefelProblem(FunctionProblem):
    name: str = "schwefel"
    dimension: int = 5
    lower_bound: float = -500.0
    upper_bound: float = 500.0
    minimize: bool = True
    objective_function_name: str = "schwefel"

    def objective(self, solution: np.ndarray) -> float:
        return float(
            418.9828872724339 * self.dimension
            - np.sum(solution * np.sin(np.sqrt(np.abs(solution))))
        )

    def best_solution(self) -> list[float]:
        return [420.96874636 for _ in range(self.dimension)]

    def best_result(self) -> float:
        return 0.0


@dataclass
class NormalizedSchwefelProblem(SchwefelProblem):
    name: str = "normalized_schwefel"
    objective_function_name: str = "normalized_schwefel"

    def objective(self, solution: np.ndarray) -> float:
        return super().objective(solution) / 4000.0


@dataclass
class GriewankProblem(FunctionProblem):
    name: str = "griewank"
    dimension: int = 5
    lower_bound: float = -600.0
    upper_bound: float = 600.0
    minimize: bool = True
    objective_function_name: str = "griewank"

    def objective(self, solution: np.ndarray) -> float:
        indices = np.arange(1, self.dimension + 1, dtype=float)
        return float(
            np.sum(solution * solution) / 4000.0
            - np.prod(np.cos(solution / np.sqrt(indices)))
            + 1.0
        )

    def best_solution(self) -> list[float]:
        return [0.0 for _ in range(self.dimension)]

    def best_result(self) -> float:
        return 0.0


@dataclass
class NormalizedGriewankProblem(GriewankProblem):
    name: str = "normalized_griewank"
    objective_function_name: str = "normalized_griewank"

    def objective(self, solution: np.ndarray) -> float:
        return super().objective(solution) / 300.0


@dataclass
class ZDT1Problem(MultiObjectiveProblem):
    name: str = "zdt1"
    dimension: int = 30
    lower_bound: float = 0.0
    upper_bound: float = 1.0
    objective_count: int = 2
    objective_names: list[str] | None = None
    objectives_minimize: list[bool] | None = None

    def __post_init__(self) -> None:
        self.objective_names = self.objective_names or ["f1", "f2"]
        self.objectives_minimize = self.objectives_minimize or [True, True]
        super().__post_init__()
        if self.dimension < 2:
            raise ValueError("ZDT1 requires dimension >= 2.")
        self.metadata.update(
            {
                "family": "ZDT",
                "pareto_set": "x[1:] = 0",
                "pareto_front": "f2 = 1 - sqrt(f1), 0 <= f1 <= 1",
            }
        )

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        candidate = self._checked_solution(solution)
        f1 = candidate[0]
        g = self._g(candidate)
        f2 = g * (1.0 - math.sqrt(f1 / g))
        return np.array([f1, f2], dtype=float)

    def _checked_solution(self, solution: np.ndarray) -> np.ndarray:
        candidate = np.asarray(solution, dtype=float).reshape(-1)
        if candidate.size != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} values, got {candidate.size}."
            )
        return np.clip(candidate, self.lower_bound, self.upper_bound)

    def _g(self, solution: np.ndarray) -> float:
        return float(1.0 + 9.0 * np.sum(solution[1:]) / (self.dimension - 1))

    def pareto_front_sample(self, count: int = 100) -> np.ndarray:
        f1 = np.linspace(0.0, 1.0, count)
        return np.column_stack([f1, 1.0 - np.sqrt(f1)])


@dataclass
class ZDT2Problem(ZDT1Problem):
    name: str = "zdt2"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.metadata.update(
            {
                "pareto_front": "f2 = 1 - f1^2, 0 <= f1 <= 1",
            }
        )

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        candidate = self._checked_solution(solution)
        f1 = candidate[0]
        g = self._g(candidate)
        f2 = g * (1.0 - (f1 / g) ** 2)
        return np.array([f1, f2], dtype=float)

    def pareto_front_sample(self, count: int = 100) -> np.ndarray:
        f1 = np.linspace(0.0, 1.0, count)
        return np.column_stack([f1, 1.0 - f1 * f1])


@dataclass
class ZDT3Problem(ZDT1Problem):
    name: str = "zdt3"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.metadata.update(
            {
                "pareto_front": (
                    "disconnected; f2 = 1 - sqrt(f1) - "
                    "f1 * sin(10*pi*f1)"
                ),
            }
        )

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        candidate = self._checked_solution(solution)
        f1 = candidate[0]
        g = self._g(candidate)
        ratio = f1 / g
        f2 = g * (1.0 - math.sqrt(ratio) - ratio * math.sin(10.0 * math.pi * f1))
        return np.array([f1, f2], dtype=float)

    def pareto_front_sample(self, count: int = 100) -> np.ndarray:
        intervals = [
            (0.0, 0.0830015349),
            (0.1822287280, 0.2577623634),
            (0.4093136748, 0.4538821041),
            (0.6183967944, 0.6525117038),
            (0.8233317983, 0.8518328654),
        ]
        points_per_interval = max(1, math.ceil(count / len(intervals)))
        f1 = np.concatenate(
            [
                np.linspace(start, end, points_per_interval)
                for start, end in intervals
            ]
        )[:count]
        f2 = 1.0 - np.sqrt(f1) - f1 * np.sin(10.0 * math.pi * f1)
        return np.column_stack([f1, f2])


@dataclass
class DTLZ2Problem(MultiObjectiveProblem):
    name: str = "dtlz2"
    dimension: int = 12
    lower_bound: float = 0.0
    upper_bound: float = 1.0
    objective_count: int = 3
    objective_names: list[str] | None = None
    objectives_minimize: list[bool] | None = None

    def __post_init__(self) -> None:
        self.objective_names = self.objective_names or [
            f"f{index + 1}" for index in range(self.objective_count)
        ]
        self.objectives_minimize = self.objectives_minimize or [
            True for _ in range(self.objective_count)
        ]
        super().__post_init__()
        if self.dimension < self.objective_count:
            raise ValueError("DTLZ2 requires dimension >= objective_count.")
        self.metadata.update(
            {
                "family": "DTLZ",
                "pareto_set": "x[objective_count - 1:] = 0.5",
                "pareto_front": "positive orthant of the unit hypersphere",
            }
        )

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        candidate = np.asarray(solution, dtype=float).reshape(-1)
        if candidate.size != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} values, got {candidate.size}."
            )
        candidate = np.clip(candidate, self.lower_bound, self.upper_bound)
        g = float(np.sum((candidate[self.objective_count - 1 :] - 0.5) ** 2))
        values = []
        for objective_index in range(self.objective_count):
            value = 1.0 + g
            cosine_count = self.objective_count - objective_index - 1
            for variable_index in range(cosine_count):
                value *= math.cos(candidate[variable_index] * math.pi / 2.0)
            if objective_index > 0:
                sine_index = self.objective_count - objective_index - 1
                value *= math.sin(candidate[sine_index] * math.pi / 2.0)
            values.append(value)
        return np.array(values, dtype=float)

    def pareto_front_sample(self, count: int = 100) -> np.ndarray:
        if self.objective_count != 3:
            raise ValueError("pareto_front_sample is implemented for 3 objectives.")
        side = max(1, math.ceil(math.sqrt(count)))
        phi = np.linspace(0.0, math.pi / 2.0, side)
        theta = np.linspace(0.0, math.pi / 2.0, side)
        points = []
        for first in phi:
            for second in theta:
                points.append(
                    [
                        math.cos(first) * math.cos(second),
                        math.cos(first) * math.sin(second),
                        math.sin(first),
                    ]
                )
        return np.array(points[:count], dtype=float)


@dataclass
class WFGProblem(MultiObjectiveProblem):
    name: str = "wfg"
    dimension: int = 10
    lower_bound: float = 0.0
    upper_bound: float = 20.0
    objective_count: int = 3
    position_parameters: int = 4
    objective_names: list[str] | None = None
    objectives_minimize: list[bool] | None = None

    def __post_init__(self) -> None:
        self.objective_names = self.objective_names or [
            f"f{index + 1}" for index in range(self.objective_count)
        ]
        self.objectives_minimize = self.objectives_minimize or [
            True for _ in range(self.objective_count)
        ]
        super().__post_init__()
        if self.objective_count < 2:
            raise ValueError("WFG problems require at least two objectives.")
        if self.position_parameters <= 0:
            raise ValueError("position_parameters must be positive.")
        if self.dimension <= self.position_parameters:
            raise ValueError("WFG dimension must exceed position_parameters.")
        if self.position_parameters % (self.objective_count - 1) != 0:
            raise ValueError(
                "position_parameters must be divisible by objective_count - 1."
            )
        self.metadata.update(
            {
                "family": "WFG",
                "position_parameters": self.position_parameters,
                "distance_parameters": self.dimension - self.position_parameters,
                "bounds": "0 <= z_i <= 2 * (i + 1)",
            }
        )

    def sample_solution(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(
            np.zeros(self.dimension, dtype=float),
            self.upper_bounds(),
        )

    def _checked_solution(self, solution: np.ndarray) -> np.ndarray:
        candidate = np.asarray(solution, dtype=float).reshape(-1)
        if candidate.size != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} values, got {candidate.size}."
            )
        return np.clip(candidate, 0.0, self.upper_bounds())

    def upper_bounds(self) -> np.ndarray:
        return 2.0 * np.arange(1, self.dimension + 1, dtype=float)

    def normalize(self, solution: np.ndarray) -> np.ndarray:
        return correct_to_01(self._checked_solution(solution) / self.upper_bounds())

    def weights(self, length: int | None = None) -> np.ndarray:
        if length is None:
            length = self.dimension
        return 2.0 * np.arange(1, length + 1, dtype=float)

    def scaling_constants(self) -> np.ndarray:
        return 2.0 * np.arange(1, self.objective_count + 1, dtype=float)

    def reduce_to_objectives(
        self,
        values: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        reduced = []
        position_group_size = self.position_parameters // (self.objective_count - 1)
        for objective_index in range(self.objective_count - 1):
            start = objective_index * position_group_size
            end = (objective_index + 1) * position_group_size
            reduced.append(r_sum(values[start:end], weights[start:end]))
        reduced.append(r_sum(values[self.position_parameters :], weights[self.position_parameters :]))
        return correct_to_01(np.array(reduced, dtype=float))

    def calculate_x(
        self,
        values: np.ndarray,
        degeneracy_parameters: list[int] | None = None,
    ) -> np.ndarray:
        if degeneracy_parameters is None:
            degeneracy_parameters = [1 for _ in range(self.objective_count - 1)]
        x = np.empty(self.objective_count, dtype=float)
        last = values[-1]
        for index in range(self.objective_count - 1):
            x[index] = max(last, degeneracy_parameters[index]) * (
                values[index] - 0.5
            ) + 0.5
        x[-1] = last
        return correct_to_01(x)

    def final_objectives(self, x: np.ndarray, h: np.ndarray) -> np.ndarray:
        return x[-1] + self.scaling_constants() * h

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data["position_parameters"] = self.position_parameters
        data["upper_bounds"] = self.upper_bounds().tolist()
        return data


@dataclass
class WFG1Problem(WFGProblem):
    name: str = "wfg1"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.metadata.update(
            {
                "features": [
                    "biased",
                    "flat regions",
                    "mixed Pareto-front shape",
                ],
            }
        )

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        y = self.normalize(solution)
        t1 = y.copy()
        t1[self.position_parameters :] = s_linear(
            t1[self.position_parameters :],
            0.35,
        )
        t2 = t1.copy()
        t2[self.position_parameters :] = b_flat(
            t2[self.position_parameters :],
            0.8,
            0.75,
            0.85,
        )
        t3 = b_poly(t2, 0.02)
        t4 = self.reduce_to_objectives(t3, self.weights())
        x = self.calculate_x(t4)
        h = np.array(
            [
                convex_shape(x, objective_index, self.objective_count)
                for objective_index in range(1, self.objective_count)
            ]
            + [mixed_shape(x, 5, 1.0)],
            dtype=float,
        )
        return self.final_objectives(x, h)


@dataclass
class WFG2Problem(WFGProblem):
    name: str = "wfg2"

    def __post_init__(self) -> None:
        super().__post_init__()
        distance_parameters = self.dimension - self.position_parameters
        if distance_parameters % 2 != 0:
            raise ValueError("WFG2 requires an even number of distance parameters.")
        self.metadata.update(
            {
                "features": [
                    "nonseparable distance reduction",
                    "convex and disconnected Pareto-front shape",
                ],
            }
        )

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        y = self.normalize(solution)
        t1 = y.copy()
        t1[self.position_parameters :] = s_linear(
            t1[self.position_parameters :],
            0.35,
        )
        t2 = reduce_wfg2_distance_pairs(t1, self.position_parameters)
        weights = np.concatenate(
            [
                self.weights(self.position_parameters),
                np.ones(t2.size - self.position_parameters, dtype=float),
            ]
        )
        t3 = self.reduce_to_objectives(t2, weights)
        x = self.calculate_x(t3)
        h = np.array(
            [
                convex_shape(x, objective_index, self.objective_count)
                for objective_index in range(1, self.objective_count)
            ]
            + [disc_shape(x, 5, 1.0, 1.0)],
            dtype=float,
        )
        return self.final_objectives(x, h)


@dataclass
class WFG3Problem(WFG2Problem):
    name: str = "wfg3"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.metadata.update(
            {
                "features": [
                    "nonseparable distance reduction",
                    "degenerate linear Pareto-front shape",
                ],
            }
        )

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        y = self.normalize(solution)
        t1 = y.copy()
        t1[self.position_parameters :] = s_linear(
            t1[self.position_parameters :],
            0.35,
        )
        t2 = reduce_wfg2_distance_pairs(t1, self.position_parameters)
        weights = np.concatenate(
            [
                self.weights(self.position_parameters),
                np.ones(t2.size - self.position_parameters, dtype=float),
            ]
        )
        t3 = self.reduce_to_objectives(t2, weights)
        degeneracy_parameters = [1] + [0 for _ in range(self.objective_count - 2)]
        x = self.calculate_x(t3, degeneracy_parameters)
        h = np.array(
            [
                linear_shape(x, objective_index, self.objective_count)
                for objective_index in range(1, self.objective_count + 1)
            ],
            dtype=float,
        )
        return self.final_objectives(x, h)


def correct_to_01(values: Any, epsilon: float = 1e-10) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    near_zero = np.logical_and(array < 0.0, array >= -epsilon)
    near_one = np.logical_and(array > 1.0, array <= 1.0 + epsilon)
    return np.where(near_zero, 0.0, np.where(near_one, 1.0, array))


def s_linear(values: Any, transition: float) -> np.ndarray:
    y = np.asarray(values, dtype=float)
    return correct_to_01(
        np.abs(y - transition) / np.abs(np.floor(transition - y) + transition)
    )


def b_flat(values: Any, level: float, lower: float, upper: float) -> np.ndarray:
    y = np.asarray(values, dtype=float)
    left = np.minimum(0.0, np.floor(y - lower)) * level * (lower - y) / lower
    right = (
        np.minimum(0.0, np.floor(upper - y))
        * (1.0 - level)
        * (y - upper)
        / (1.0 - upper)
    )
    return correct_to_01(level + left - right)


def b_poly(values: Any, alpha: float) -> np.ndarray:
    return correct_to_01(np.asarray(values, dtype=float) ** alpha)


def r_sum(values: Any, weights: Any) -> float:
    y = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    return float(np.sum(y * w) / np.sum(w))


def r_nonsep(values: Any, group_size: int) -> float:
    y = np.asarray(values, dtype=float)
    denominator = (
        y.size
        / group_size
        * math.ceil(group_size / 2.0)
        * (1.0 + 2.0 * group_size - 2.0 * math.ceil(group_size / 2.0))
    )
    total = float(np.sum(y))
    for index in range(y.size):
        for offset in range(group_size - 1):
            total += abs(y[index] - y[(index + offset + 1) % y.size])
    return float(total / denominator)


def reduce_wfg2_distance_pairs(
    values: np.ndarray,
    position_parameters: int,
) -> np.ndarray:
    reduced = list(values[:position_parameters])
    distance_values = values[position_parameters:]
    for index in range(0, len(distance_values), 2):
        reduced.append(r_nonsep(distance_values[index : index + 2], 2))
    return correct_to_01(np.array(reduced, dtype=float))


def linear_shape(x: np.ndarray, objective_index: int, objective_count: int) -> float:
    value = 1.0
    for index in range(objective_count - objective_index):
        value *= x[index]
    if objective_index > 1:
        value *= 1.0 - x[objective_count - objective_index]
    return float(correct_to_01(value))


def convex_shape(x: np.ndarray, objective_index: int, objective_count: int) -> float:
    value = 1.0
    for index in range(objective_count - objective_index):
        value *= 1.0 - math.cos(x[index] * math.pi / 2.0)
    if objective_index > 1:
        value *= 1.0 - math.sin(
            x[objective_count - objective_index] * math.pi / 2.0
        )
    return float(correct_to_01(value))


def mixed_shape(x: np.ndarray, oscillations: int, alpha: float) -> float:
    value = (
        1.0
        - x[0]
        - math.cos(2.0 * oscillations * math.pi * x[0] + math.pi / 2.0)
        / (2.0 * oscillations * math.pi)
    ) ** alpha
    return float(correct_to_01(value))


def disc_shape(
    x: np.ndarray,
    oscillations: int,
    alpha: float,
    beta: float,
) -> float:
    value = 1.0 - x[0] ** alpha * (
        math.cos(oscillations * x[0] ** beta * math.pi) ** 2
    )
    return float(correct_to_01(value))


def sphere(solution: Any) -> float:
    return SphereProblem(dimension=len(solution)).evaluate(solution)


def sphere_problem(dimension: int = 5) -> SphereProblem:
    return SphereProblem(dimension=dimension)
