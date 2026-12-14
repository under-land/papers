"""Direct PySwarms binary PSO integration with evaluated-population snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
from threading import RLock
from typing import Any

import numpy as np

from src.experiment import RunContext, RunResult, to_jsonable
from src.recording import PopulationRecorder
from .base import Optimizer, shared_initial_population
from .pymoo_wrappers import is_binary_problem


# PySwarms uses NumPy's legacy process-global RNG. Serialize our calls and restore
# its state even if evaluation fails. Unrelated code must not use that RNG
# concurrently; use separate processes for parallel experiments.
_RNG_LOCK = RLock()


@dataclass
class PySwarmsBinaryPSOOptimizer(Optimizer):
    """Delegate all swarm updates to pyswarms.discrete.binary.BinaryPSO.

    Coefficients are explicit experiment settings, not library defaults. A None
    neighborhood_size selects a global neighborhood (k = population_size).
    """

    name: str = "pyswarms_binary_pso"
    population_size: int = 100
    cognitive_coefficient: float = 1.5
    social_coefficient: float = 1.5
    inertia: float = 0.7
    neighborhood_size: int | None = None
    distance_norm: int = 2
    velocity_clamp: tuple[float, float] | None = None

    def run(self, problem: Any, context: RunContext, max_iterations: int) -> RunResult:
        if int(getattr(problem, "objective_count", 1)) != 1:
            raise ValueError("PySwarmsBinaryPSOOptimizer requires a single objective.")
        if not is_binary_problem(problem):
            raise ValueError("PySwarmsBinaryPSOOptimizer requires a binary problem.")
        if self.population_size <= 1 or problem.dimension <= 0:
            raise ValueError("population_size must exceed one and dimension must be positive.")
        neighbors = self.neighborhood_size if self.neighborhood_size is not None else self.population_size
        if not 1 <= neighbors <= self.population_size or self.distance_norm not in (1, 2):
            raise ValueError("Invalid neighborhood_size or distance_norm.")
        coefficients = [self.cognitive_coefficient, self.social_coefficient, self.inertia]
        if not np.all(np.isfinite(coefficients)) or np.any(np.asarray(coefficients) < 0):
            raise ValueError("PSO coefficients must be finite and non-negative.")
        if self.velocity_clamp is not None:
            clamp = np.asarray(self.velocity_clamp)
            if clamp.shape != (2,) or not np.all(np.isfinite(clamp)) or clamp[0] >= clamp[1]:
                raise ValueError("velocity_clamp must contain two finite ordered values.")
        shared = shared_initial_population(context, self.population_size, problem.dimension)
        if shared is not None and not np.all(np.isin(shared, [0, 1])):
            raise ValueError("Binary initial_population must contain only 0 and 1.")
        options = dict(c1=self.cognitive_coefficient, c2=self.social_coefficient,
                       w=self.inertia, k=neighbors, p=self.distance_norm)
        metadata = {**self.to_json(), "optimizer": self.name, "seed": context.seed,
                    "implementation": "pyswarms.discrete.binary.BinaryPSO",
                    "variable_mode": "binary", "options": options,
                    "population_semantics": "evaluated_swarm_before_velocity_and_position_update",
                    "evaluations": 0, "samples": [], "archive": [], "archive_size": 0}
        if max_iterations <= 0:
            return RunResult(metadata=to_jsonable(metadata))
        from pyswarms.discrete.binary import BinaryPSO

        recorder = PopulationRecorder(context, problem)
        iteration = 0
        evaluations = 0
        samples = metadata["samples"]
        sign = 1.0 if problem.minimize else -1.0

        def objective(population: np.ndarray) -> np.ndarray:
            nonlocal iteration, evaluations
            costs = []
            for candidate in population:
                solution = candidate.astype(int, copy=True)
                values = np.asarray(problem.evaluate(solution), dtype=float).reshape(-1)
                if values.size != 1 or not np.all(np.isfinite(values)):
                    raise ValueError("Expected one finite objective.")
                if context.save_evaluated_samples:
                    samples.append({"solution": solution.tolist(), "objectives": values.tolist()})
                costs.append(sign * float(values[0]))
            evaluations += len(population)
            recorder.record(iteration, evaluations,
                            [candidate.astype(int, copy=True) for candidate in population],
                            np.asarray(costs) * sign)
            iteration += 1
            return np.asarray(costs)

        with _RNG_LOCK:
            state = np.random.get_state()
            try:
                np.random.seed(context.seed)
                swarm = BinaryPSO(n_particles=self.population_size, dimensions=problem.dimension,
                                  options=options, init_pos=shared, velocity_clamp=self.velocity_clamp)
                best_cost, best_solution = swarm.optimize(objective, iters=max_iterations, verbose=False)
            finally:
                np.random.set_state(state)
        metadata.update(evaluations=evaluations, archive_size=1,
                        archive=[{"solution": best_solution.astype(int).tolist(),
                                  "objectives": [sign * float(best_cost)]}])
        steps = recorder.finish()
        metadata.update(recorder.metadata())
        if not context.save_evaluated_samples:
            metadata.pop("samples", None)
        return RunResult(steps=steps, metadata=to_jsonable(metadata))

    def to_json(self) -> dict[str, Any]:
        return to_jsonable({**super().to_json(), "backend": "pyswarms",
                           "backend_version": version("pyswarms"),
                           "population_size": self.population_size,
                           "cognitive_coefficient": self.cognitive_coefficient,
                           "social_coefficient": self.social_coefficient, "inertia": self.inertia,
                           "neighborhood_size": self.neighborhood_size,
                           "distance_norm": self.distance_norm, "velocity_clamp": self.velocity_clamp})
