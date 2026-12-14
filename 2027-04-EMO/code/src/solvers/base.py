from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.experiment import JsonDict, RunContext, RunResult, to_jsonable


@dataclass
class Optimizer:
    name: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def run(
        self,
        problem: Any,
        context: RunContext,
        max_iterations: int,
    ) -> RunResult:
        raise NotImplementedError("Optimizer subclasses must implement run().")

    def to_json(self) -> JsonDict:
        return to_jsonable(
            {
                "class": f"{type(self).__module__}.{type(self).__qualname__}",
                "name": self.name,
                "metadata": self.metadata,
            }
        )


def shared_initial_population(
    context: RunContext,
    population_size: int,
    dimension: int,
) -> np.ndarray | None:
    values = context.shared_inputs.get("initial_population")
    if values is None:
        return None
    population = np.asarray(values)
    if population.shape != (population_size, dimension):
        raise ValueError(
            "Shared initial_population must have shape "
            f"({population_size}, {dimension}), got {population.shape}."
        )
    return population.copy()
