from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .base import OptimizationProblem


TASK_NAMES = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "a",
]


@dataclass
class FactoryRobotRouteProblem(OptimizationProblem):
    name: str = "factory_robot_route"
    dimension: int = 0
    lower_bound: float = 0.0
    upper_bound: Any = 0.0
    area_size: float = 1000.0
    tasks: int | list[str] = 8
    stations: int | dict[str, list[tuple[float, float]]] = 5
    start: tuple[float, float] = (0.0, 0.0)
    manhattan_distance: bool = False
    return_to_start: bool = False
    seed: int = 0
    minimize: bool = True
    task_names: list[str] = field(default_factory=lambda: TASK_NAMES.copy())

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        if isinstance(self.tasks, int):
            self.tasks = self.task_names[: self.tasks]
        if isinstance(self.stations, int):
            station_count = self.stations
            self.stations = {
                task: [
                    (
                        float(rng.uniform(0.0, self.area_size)),
                        float(rng.uniform(0.0, self.area_size)),
                    )
                    for _ in range(station_count)
                ]
                for task in self.tasks
            }
        self.dimension = len(self.tasks)
        self.lower_bound = 0.0
        self.upper_bound = np.array(
            [len(self.stations[task]) - 1 for task in self.tasks],
            dtype=float,
        )
        self.metadata.update(
            {
                "area_size": self.area_size,
                "tasks": self.tasks,
                "stations": self.stations,
                "start": self.start,
                "manhattan_distance": self.manhattan_distance,
                "return_to_start": self.return_to_start,
                "seed": self.seed,
            }
        )

    def sample_solution(self, rng: np.random.Generator) -> np.ndarray:
        return np.array(
            [
                int(rng.integers(0, len(self.stations[task])))
                for task in self.tasks
            ],
            dtype=int,
        )

    def evaluate(self, solution: Any) -> float:
        candidate = self.normalize_solution(solution)
        current_position = self.start
        total_cost = 0.0
        path = [
            self.stations[task][candidate[index]]
            for index, task in enumerate(self.tasks)
        ]
        if self.return_to_start:
            path.append(self.start)

        for target_position in path:
            total_cost += self._distance(current_position, target_position)
            current_position = target_position
        return total_cost

    def _distance(
        self,
        current_position: tuple[float, float],
        target_position: tuple[float, float],
    ) -> float:
        if self.manhattan_distance:
            return abs(current_position[0] - target_position[0]) + abs(
                current_position[1] - target_position[1]
            )
        return math.sqrt(
            (current_position[0] - target_position[0]) ** 2
            + (current_position[1] - target_position[1]) ** 2
        )

    def normalize_solution(self, solution: Any) -> list[int]:
        candidate = [int(value) for value in solution]
        if len(candidate) != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} station choices, got {len(candidate)}."
            )
        return [
            value % len(self.stations[task])
            for value, task in zip(candidate, self.tasks)
        ]


@dataclass
class NonEuclideanFactoryRobotRouteProblem(OptimizationProblem):
    name: str = "non_euclidean_factory_robot_route"
    dimension: int = 0
    lower_bound: float = 0.0
    upper_bound: Any = 0.0
    min_cost: float = 0.0
    max_cost: float = 100.0
    tasks: int | list[str] = 8
    stations: int | dict[str, list[list[float]]] = 5
    return_to_start: bool = False
    seed: int = 0
    minimize: bool = True
    task_names: list[str] = field(default_factory=lambda: TASK_NAMES.copy())

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        if isinstance(self.tasks, int):
            self.tasks = self.task_names[: self.tasks]
        if isinstance(self.stations, int):
            station_count = self.stations
            self.stations = {
                task: rng.uniform(
                    self.min_cost,
                    self.max_cost,
                    size=(station_count, station_count),
                ).tolist()
                for task in self.tasks
            }
        self.dimension = len(self.tasks)
        self.lower_bound = 0.0
        self.upper_bound = np.array(
            [len(self.stations[task]) - 1 for task in self.tasks],
            dtype=float,
        )
        self.metadata.update(
            {
                "min_cost": self.min_cost,
                "max_cost": self.max_cost,
                "tasks": self.tasks,
                "stations": self.stations,
                "return_to_start": self.return_to_start,
                "seed": self.seed,
            }
        )

    def sample_solution(self, rng: np.random.Generator) -> np.ndarray:
        return np.array(
            [
                int(rng.integers(0, len(self.stations[task])))
                for task in self.tasks
            ],
            dtype=int,
        )

    def evaluate(self, solution: Any) -> float:
        candidate = self.normalize_solution(solution)
        path = [candidate[index] for index, task in enumerate(self.tasks)]
        if self.return_to_start:
            path.append(0)

        current_station = 0
        total_cost = 0.0
        path_tasks = list(self.tasks)
        if self.return_to_start:
            path_tasks.append(self.tasks[-1])
        for task_name, target_station in zip(path_tasks, path):
            total_cost += self.stations[task_name][current_station][target_station]
            current_station = target_station

        return total_cost / (self.max_cost * len(self.tasks))

    def normalize_solution(self, solution: Any) -> list[int]:
        candidate = [int(value) for value in solution]
        if len(candidate) != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} station choices, got {len(candidate)}."
            )
        return [
            value % len(self.stations[task])
            for value, task in zip(candidate, self.tasks)
        ]


class FactoryRobotRoute(FactoryRobotRouteProblem):
    pass


class NonEuclideanFactoryRobotRoute(NonEuclideanFactoryRobotRouteProblem):
    pass
