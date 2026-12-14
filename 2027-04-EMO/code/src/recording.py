"""Population retention without changing optimization or consuming randomness."""

from __future__ import annotations

import copy
from typing import Any

from .experiment import OptimizationStep, RunContext, to_jsonable
from .observations import CandidateObservation, EvaluationCounts, StepObservation


class StepRecorder:
    """Keep the first, final and every Nth zero-based set of kept candidates.

    Objective values are supplied from the optimizer's evaluation cache. Sparse
    traces retain all generations' individual fitnesses in a compact history.
    """

    def __init__(self, context: RunContext, problem: Any):
        self.callback = context.observation_callback
        self.save_fitness_history = context.save_fitness_history
        self.interval = context.save_every_generations
        if isinstance(self.interval, bool) or not isinstance(self.interval, int) or self.interval < 1:
            raise ValueError("save_every_generations must be a positive integer.")
        self.directions = list(getattr(problem, "objectives_minimize", None)
                               or [bool(problem.minimize)] * getattr(problem, "objective_count", 1))
        self.steps: list[OptimizationStep] = []
        self.last: OptimizationStep | None = None
        self.history: list[list[Any]] = []
        self.evaluations = EvaluationCounts()
        self.snapshot_counts = {}
        self.step_count = 0
        self.step_unit = None
        self.last_iteration = -1

    def record(self, iteration: int, evaluations: int, solutions: Any, fitnesses: Any) -> None:
        """Compatibility entry point for existing population-based adapters."""
        if evaluations < self.evaluations.full:
            raise ValueError("Cumulative evaluations cannot decrease.")
        values = list(fitnesses)
        candidates = tuple(CandidateObservation(solution, value) for solution, value in zip(solutions, values))
        self.observe(StepObservation(iteration, candidates,
                                    EvaluationCounts(full=evaluations-self.evaluations.full), "generation"))

    def observe(self, observation: StepObservation) -> None:
        if observation.iteration <= self.last_iteration:
            raise ValueError("Observation step indices must increase strictly.")
        if self.step_unit is not None and self.step_unit != observation.unit:
            raise ValueError("Step units cannot change within a run.")
        self.last_iteration = observation.iteration
        self.step_unit = observation.unit
        self.step_count += 1
        self.evaluations = self.evaluations + observation.evaluations
        # Callbacks see all ephemeral flags, independently of persistence policy.
        if self.callback is not None:
            self.callback(observation)
        kept = [candidate for candidate in observation.candidates if "kept" in candidate.flags]
        self.last = OptimizationStep(observation.iteration, self.evaluations.full,
                                     copy.deepcopy([candidate.solution for candidate in kept]))
        iteration = observation.iteration
        if not self.steps or iteration % self.interval == 0:
            self.steps.append(self.last)
            self.snapshot_counts[str(iteration)] = self.evaluations.to_json()
        if self.interval > 1 and self.save_fitness_history:
            values = to_jsonable([candidate.objectives for candidate in kept])
            if len(self.directions) == 1:
                values = [float(v[0] if isinstance(v, list) else v) for v in values]
            self.history.append([iteration, self.evaluations.full, values])

    def finish(self) -> list[OptimizationStep]:
        if self.last is not None and (not self.steps or self.steps[-1].iteration != self.last.iteration):
            self.steps.append(self.last)
        if self.last is not None:
            self.snapshot_counts[str(self.last.iteration)] = self.evaluations.to_json()
        return self.steps

    def metadata(self) -> dict[str, Any]:
        result = {"evaluation_counts": self.evaluations.to_json(),
                  "snapshot_evaluation_counts": self.snapshot_counts, "step_unit": self.step_unit}
        if self.interval == 1:
            return result
        result.update({
            "recording": {"save_every_generations": self.interval,
                          "generations": self.step_count,
                          "saved_iterations": [s.iteration for s in self.steps],
                          "first_and_final_always_saved": True},
        })
        if self.save_fitness_history:
            result["fitness_history"] = {"schema": "alice.population_fitness.v1",
                                "objectives_minimize": self.directions,
                                        "steps": self.history}
        return result


# Historical adapters can keep their existing import and record() entry point.
PopulationRecorder = StepRecorder
