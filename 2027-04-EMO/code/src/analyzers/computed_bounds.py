"""Run objective extrema and opt-in consumers of study-wide bounds."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from src.experiment import Experiment, JsonDict, to_jsonable
from src.storage import read_json, write_json

from .base import Analyzer, AnalyzerLevel
from .obn import evaluate_objective_matrix


RUN_BOUNDS_FILENAME = "objective_bounds.json"
STUDY_BOUNDS_FILENAME = "fancy_fitness_scales.json"


@dataclass
class ComputedObjectiveBoundsRunAnalyzer(Analyzer):
    """Record extrema of every finite population objective vector in one run."""

    provides_computed_bounds: ClassVar[bool] = True
    name: str = "computed_objective_bounds"
    level: AnalyzerLevel = "run"
    output_filename: str = RUN_BOUNDS_FILENAME

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        objective_count = int(getattr(experiment.problem, "objective_count", 1))
        metadata = getattr(experiment.problem, "metadata", {}) or {}
        fixed_lower = np.asarray(metadata.get("objective_lower_bounds", []), dtype=float)
        fixed_upper = np.asarray(metadata.get("objective_upper_bounds", []), dtype=float)
        fixed = (
            fixed_lower.shape == (objective_count,)
            and fixed_upper.shape == (objective_count,)
            and np.all(np.isfinite(fixed_lower))
            and np.all(np.isfinite(fixed_upper))
            and np.all(fixed_upper > fixed_lower)
        )
        output = run_dir / "analysis" / self.output_filename
        output.parent.mkdir(parents=True, exist_ok=True)
        if fixed:
            write_json(output, {
                "schema": "alice.computed_objective_bounds.v1",
                "status": "complete",
                "source": "problem_metadata",
                "objective_count": objective_count,
                "lower": fixed_lower.tolist(),
                "upper": fixed_upper.tolist(),
                "observations": 0,
            })
            return

        lower = np.full(objective_count, np.inf)
        upper = np.full(objective_count, -np.inf)
        count = 0
        result_path = run_dir / "result.json"
        history = (read_json(result_path).get("metadata", {}).get("fitness_history", {})
                   if result_path.is_file() else {})
        for _iteration, _evaluations, fitnesses in history.get("steps", []):
            if not fitnesses:
                continue
            values = np.asarray(fitnesses, dtype=float).reshape(-1, objective_count)
            if not np.all(np.isfinite(values)):
                raise ValueError("Fitness history contains non-finite objectives.")
            lower = np.minimum(lower, values.min(axis=0))
            upper = np.maximum(upper, values.max(axis=0))
            count += len(values)
        trace = run_dir / "trace.jsonl"
        if not count and trace.is_file():
            with trace.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    step = json.loads(line)
                    solutions = step.get("current_solutions") or []
                    if not solutions:
                        continue
                    values = evaluate_objective_matrix(
                        solutions, experiment.problem, objective_count
                    )
                    if values.size:
                        lower = np.minimum(lower, np.min(values, axis=0))
                        upper = np.maximum(upper, np.max(values, axis=0))
                        count += len(values)
        write_json(output, {
            "schema": "alice.computed_objective_bounds.v1",
            "status": "complete" if count else "skipped",
            "source": "fitness_history" if history.get("steps") else "run_trace",
            "objective_count": objective_count,
            "lower": lower.tolist() if count else None,
            "upper": upper.tolist() if count else None,
            "observations": count,
        })

    def to_json(self) -> JsonDict:
        return to_jsonable({**super().to_json(), "output_filename": self.output_filename})


@dataclass
class WithComputedBounds:
    """Defer an experiment analyzer until the study's shared box is available.

    The wrapped analyzer must expose a ``fitness_scale`` setting. The runner
    enforces the stage boundary; this wrapper only injects the saved artifact.
    """

    analyzer: Analyzer
    bounds_filename: str = STUDY_BOUNDS_FILENAME
    name: str = field(init=False)
    level: AnalyzerLevel = field(init=False, default="experiment")
    requires_computed_bounds: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.analyzer.level != "experiment" or not hasattr(self.analyzer, "fitness_scale"):
            raise TypeError("WithComputedBounds requires an experiment analyzer with fitness_scale")
        self.name = self.analyzer.name

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        study_dir = next(
            (parent for parent in experiment_dir.parents
             if (parent / "analysis" / self.bounds_filename).is_file()),
            None,
        )
        if study_dir is None:
            raise FileNotFoundError(
                f"No study-level {self.bounds_filename} for {experiment_dir}"
            )
        relative = experiment_dir.relative_to(study_dir)
        bounds = read_json(study_dir / "analysis" / self.bounds_filename)
        settings = bounds.get("settings") or {}
        setting = relative.parts[0]
        if setting not in settings:
            matches = [
                name for name, item in settings.items()
                if relative.as_posix() in item.get("experiments", [])
                or experiment_dir.name in item.get("experiments", [])
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one bounds setting for {relative}, found {matches}"
                )
            setting = matches[0]
        scale = settings.get(setting)
        if scale is None:
            raise ValueError(f"No computed objective bounds for {setting}")
        configured = copy.copy(self.analyzer)
        configured.fitness_scale = (
            scale if scale.get("source") == "study_calibration" else None
        )
        configured.analyze_experiment(experiment, experiment_dir)

    def to_json(self) -> JsonDict:
        return to_jsonable({
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "name": self.name,
            "level": self.level,
            "requires_computed_bounds": True,
            "bounds_filename": self.bounds_filename,
            "analyzer": self.analyzer.to_json(),
        })
