from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .base import OptimizationProblem


@dataclass
class RoomWalkProblem(OptimizationProblem):
    name: str = "room_walk"
    dimension: int = 20
    lower_bound: float = -0.3
    upper_bound: float = 0.3
    step_count: int = 10
    step_size: float = 0.3
    target_area: tuple[tuple[float, float], tuple[float, float]] = ((0.4, 0.8), (0.6, 1.0))
    obstacle: tuple[tuple[float, float], tuple[float, float]] = ((0.2, 0.2), (0.8, 0.8))
    start: tuple[float, float] = (0.5, 0.1)
    penalty: float = -0.1
    reward: float = 1.0
    minimize: bool = False

    def __post_init__(self) -> None:
        self.dimension = 2 * self.step_count
        self.lower_bound = -self.step_size
        self.upper_bound = self.step_size

    def evaluate(self, solution: Any) -> float:
        candidate = np.asarray(solution, dtype=float)
        current_position = np.asarray(self.start, dtype=float)
        current_reward = 0.0

        for index in range(0, len(candidate), 2):
            step = candidate[index : index + 2]
            next_position = current_position + step
            if self._outside_room(next_position) or self._inside_box(next_position, self.obstacle):
                current_reward += self.penalty
            else:
                current_position = next_position
                if self._inside_box(current_position, self.target_area):
                    current_reward += self.reward

        return current_reward

    @staticmethod
    def _outside_room(position: np.ndarray) -> bool:
        return bool(
            position[0] < 0.0
            or position[0] > 1.0
            or position[1] < 0.0
            or position[1] > 1.0
        )

    @staticmethod
    def _inside_box(
        position: np.ndarray,
        box: tuple[tuple[float, float], tuple[float, float]],
    ) -> bool:
        return bool(
            position[0] > box[0][0]
            and position[0] < box[1][0]
            and position[1] > box[0][1]
            and position[1] < box[1][1]
        )


@dataclass
class NormalizedRoomWalkProblem(RoomWalkProblem):
    name: str = "normalized_room_walk"

    def evaluate(self, solution: Any) -> float:
        return super().evaluate(solution) / float(self.step_count)
