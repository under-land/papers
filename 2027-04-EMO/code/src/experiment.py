from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


JsonDict = dict[str, Any]


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    return value


@dataclass(frozen=True)
class OptimizationStep:
    iteration: int
    evaluation_count: int
    current_solutions: list[Any] = field(default_factory=list)

    def to_json(self) -> JsonDict:
        return to_jsonable(asdict(self))


@dataclass
class RunResult:
    steps: list[OptimizationStep] = field(default_factory=list)
    metadata: JsonDict = field(default_factory=dict)

    def to_json(self) -> JsonDict:
        return {
            "steps": [step.to_json() for step in self.steps],
            "metadata": to_jsonable(self.metadata),
        }


@dataclass
class RunContext:
    run_id: str
    run_index: int
    seed: int
    run_dir: Path
    rng: np.random.Generator
    shared_inputs: JsonDict = field(default_factory=dict)
    save_every_generations: int = 1
    save_evaluated_samples: bool = True
    storage_mode: str = "legacy"
    observation_callback: Any = None
    save_fitness_history: bool = True


@dataclass
class Experiment:
    target_runs: int
    name: str | None = None
    base_seed: int = 0
    run_analyzers: list[Any] = field(default_factory=list)
    experiment_analyzers: list[Any] = field(default_factory=list)
    setup_analyzers: list[Any] = field(default_factory=list)
    storage_mode: str = "legacy"

    def run(self, context: RunContext) -> RunResult:
        raise NotImplementedError("Experiment subclasses must implement run().")

    def seed_for_run(self, run_index: int) -> int:
        seed_sequence = np.random.SeedSequence([self.base_seed, run_index])
        return int(seed_sequence.generate_state(1, dtype=np.uint32)[0])

    def to_json(self) -> JsonDict:
        data = {
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "name": self.name,
            "target_runs": self.target_runs,
            "base_seed": self.base_seed,
            "run_analyzers": [analyzer.to_json() for analyzer in self.run_analyzers],
            "experiment_analyzers": [
                analyzer.to_json() for analyzer in self.experiment_analyzers
            ],
            "setup_analyzers": [
                analyzer.to_json() for analyzer in self.setup_analyzers
            ],
        }
        if self.storage_mode != "legacy":
            data["storage_mode"] = self.storage_mode
        return data


@dataclass
class OptimizationExperiment(Experiment):
    problem: Any = None
    optimizer: Any = None
    max_iterations: int = 100
    save_every_generations: int = 1
    save_evaluated_samples: bool = True
    save_fitness_history: bool = True

    def run(self, context: RunContext) -> RunResult:
        if self.optimizer is None:
            raise ValueError("OptimizationExperiment requires an optimizer.")
        if (isinstance(self.save_every_generations, bool)
                or not isinstance(self.save_every_generations, int)
                or self.save_every_generations < 1):
            raise ValueError("save_every_generations must be a positive integer.")
        recording_context = replace(
            context, save_every_generations=self.save_every_generations,
            save_evaluated_samples=self.save_evaluated_samples,
            save_fitness_history=self.save_fitness_history,
        )
        result = self.optimizer.run(self.problem, recording_context, self.max_iterations)
        # Portable fallback for optimizers that do not implement online recording.
        if self.save_every_generations > 1 and "recording" not in result.metadata:
            from .recording import PopulationRecorder
            recorder = PopulationRecorder(recording_context, self.problem)
            for step in result.steps:
                recorder.record(step.iteration, step.evaluation_count, step.current_solutions,
                                [self.problem.evaluate(x) for x in step.current_solutions])
            result.steps = recorder.finish()
            result.metadata.update(recorder.metadata())
        if not self.save_evaluated_samples:
            result.metadata.pop("samples", None)
        if not self.save_fitness_history:
            result.metadata.pop("fitness_history", None)
        return result

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data["max_iterations"] = self.max_iterations
        if self.save_every_generations != 1:
            data["save_every_generations"] = self.save_every_generations
        if not self.save_evaluated_samples:
            data["save_evaluated_samples"] = False
        if not self.save_fitness_history:
            data["save_fitness_history"] = False
        if hasattr(self.problem, "to_json"):
            data["problem"] = self.problem.to_json()
        else:
            data["problem"] = repr(self.problem)
        if hasattr(self.optimizer, "to_json"):
            data["optimizer"] = self.optimizer.to_json()
        else:
            data["optimizer"] = repr(self.optimizer)
        return data


def require_experiment(value: Any) -> Experiment:
    if not isinstance(value, Experiment):
        raise TypeError(
            "setup() must return an instance of Experiment or one of its subclasses."
        )
    return value


def steps_from_iterable(steps: Iterable[OptimizationStep]) -> RunResult:
    return RunResult(steps=list(steps))
