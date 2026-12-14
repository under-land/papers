from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.experiment import JsonDict, to_jsonable
from src.instance_archive import InstanceArchive


SharedInputFactory = Callable[[np.random.Generator, int], dict[str, Any]]
LineHook = Callable[[Path, list[Path]], None]


@dataclass
class InitialPopulationFactory:
    """Create a deterministic population from a portable Alice problem."""

    problem: Any
    population_size: int

    def __call__(self, rng: np.random.Generator, run_index: int) -> dict[str, Any]:
        if self.population_size <= 0:
            raise ValueError("population_size must be positive.")
        population = [
            to_jsonable(self.problem.sample_solution(rng))
            for _ in range(self.population_size)
        ]
        problem_data = (
            self.problem.to_json() if hasattr(self.problem, "to_json") else repr(self.problem)
        )
        encoded = json.dumps(to_jsonable(problem_data), sort_keys=True).encode("utf-8")
        return {
            "initial_population": population,
            "population_size": self.population_size,
            "problem_fingerprint": hashlib.sha256(encoded).hexdigest(),
        }

    def to_json(self) -> JsonDict:
        return {
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "population_size": self.population_size,
            "problem": self.problem.to_json() if hasattr(self.problem, "to_json") else repr(self.problem),
        }


@dataclass
class ArchivedInitialPopulationFactory:
    """Read pre-recorded run populations exclusively through InstanceArchive."""

    problem: Any
    population_size: int
    archive: InstanceArchive
    instance_key: str
    payload: str = "data.npy"

    def __post_init__(self):
        populations = self.archive.get_array(self.instance_key, self.payload)
        if (populations.ndim != 3 or populations.shape[1:] != (self.population_size, self.problem.dimension)
                or not populations.shape[0] or not np.isin(populations, [0, 1]).all()):
            raise ValueError("Archived populations must be run-by-population-by-dimension binary arrays.")
        self._populations = populations
        self._populations.setflags(write=False)
        self._checksum = self.archive.describe(self.instance_key)["payloads"][self.payload]["sha256"]

    def __call__(self, rng, run_index):
        if not 0 <= run_index < len(self._populations):
            raise IndexError("No recorded initialization for this run index.")
        encoded = json.dumps(to_jsonable(self.problem.to_json()), sort_keys=True).encode("utf-8")
        return {"initial_population": self._populations[run_index].tolist(),
                "population_size": self.population_size,
                "problem_fingerprint": hashlib.sha256(encoded).hexdigest(),
                "initialization": {"instance_key": self.instance_key, "payload": self.payload,
                                   "sha256": self._checksum, "run_index": run_index}}

    def to_json(self):
        return {"class": f"{type(self).__module__}.{type(self).__qualname__}",
                "population_size": self.population_size, "problem": self.problem.to_json(),
                "instance_key": self.instance_key, "payload": self.payload, "sha256": self._checksum,
                "recorded_runs": len(self._populations)}


@dataclass
class ExperimentLine:
    """A matched collection of experiments sharing per-run inputs."""

    name: str
    target_runs: int
    base_seed: int = 0
    shared_input_factory: SharedInputFactory | None = None
    analyzers: list[Any] = field(default_factory=list)
    prepare_hook: LineHook | None = None
    finalize_hook: LineHook | None = None

    def seed_for_run(self, run_index: int) -> int:
        sequence = np.random.SeedSequence([self.base_seed, run_index])
        return int(sequence.generate_state(1, dtype=np.uint32)[0])

    def shared_inputs_for_run(self, run_index: int) -> dict[str, Any]:
        if self.shared_input_factory is None:
            return {}
        seed = self.seed_for_run(run_index)
        payload = self.shared_input_factory(np.random.default_rng(seed), run_index)
        return to_jsonable({
            "schema": "alice.experiment_line.shared_inputs.v1",
            "line": self.name,
            "run_index": run_index,
            "seed": seed,
            **payload,
        })

    def prepare(self, line_dir: Path, experiment_dirs: list[Path]) -> None:
        if self.prepare_hook is not None:
            self.prepare_hook(line_dir, experiment_dirs)

    def finalize(self, line_dir: Path, experiment_dirs: list[Path]) -> None:
        if self.finalize_hook is not None:
            self.finalize_hook(line_dir, experiment_dirs)

    def to_json(self) -> JsonDict:
        factory = self.shared_input_factory
        return to_jsonable({
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "name": self.name,
            "target_runs": self.target_runs,
            "base_seed": self.base_seed,
            "shared_input_factory": (
                factory.to_json() if hasattr(factory, "to_json") else repr(factory)
            ),
            "analyzers": [analyzer.to_json() for analyzer in self.analyzers],
            "has_prepare_hook": self.prepare_hook is not None,
            "has_finalize_hook": self.finalize_hook is not None,
        })


def require_experiment_line(value: Any) -> ExperimentLine:
    if not isinstance(value, ExperimentLine):
        raise TypeError("A line setup() must return an ExperimentLine.")
    return value
