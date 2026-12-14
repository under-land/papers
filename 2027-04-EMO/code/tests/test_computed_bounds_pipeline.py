from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.analyzers.computed_bounds import (
    ComputedObjectiveBoundsRunAnalyzer,
    WithComputedBounds,
)
from src.analyzers.study_level import FancyFitnessScaleStudyAnalyzer
from src.experiment import OptimizationExperiment
from src.runner import (
    backfill_computed_run_bounds,
    computed_run_bounds_tasks,
    experiment_analysis_tasks,
    run_study_analyzers,
)
from src.study import Study


class _Problem:
    objective_count = 2
    metadata: dict = {}

    def evaluate(self, solution):
        return solution


class _Fancy:
    name = "fancy"
    level = "experiment"
    fitness_scale = None

    def analyze_experiment(self, experiment, experiment_dir):
        (experiment_dir / "received_scale.json").write_text(
            json.dumps(self.fitness_scale), encoding="utf-8"
        )

    def to_json(self):
        return {"name": self.name, "level": self.level}


class ComputedBoundsPipelineTests(unittest.TestCase):
    def test_run_bounds_include_every_recorded_generation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory)
            (run_dir / "trace.jsonl").write_text(
                '\n'.join([
                    json.dumps({"current_solutions": [[1, 8], [3, 4]]}),
                    json.dumps({"current_solutions": [[-2, 7], [5, 2]]}),
                ]) + '\n', encoding="utf-8"
            )
            experiment = OptimizationExperiment(target_runs=1, problem=_Problem())

            ComputedObjectiveBoundsRunAnalyzer().analyze_run(experiment, run_dir)

            bounds = json.loads((run_dir / "analysis" / "objective_bounds.json").read_text())
            self.assertEqual(bounds["lower"], [-2, 2])
            self.assertEqual(bounds["upper"], [5, 8])
            self.assertEqual(bounds["observations"], 4)

    def test_study_reduces_run_bounds_before_dependent_analyzer(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            study_dir = Path(temporary_directory)
            experiment_dirs = [study_dir / "setting" / name for name in ("a", "b")]
            for experiment_dir, lower, upper in zip(
                experiment_dirs, ([1, 3], [-2, 4]), ([5, 7], [2, 10])
            ):
                run_dir = experiment_dir / "run-1"
                (run_dir / "analysis").mkdir(parents=True)
                (run_dir / "status.json").write_text('{"status":"complete"}')
                (run_dir / "analysis" / "objective_bounds.json").write_text(
                    json.dumps({
                        "status": "complete", "objective_count": 2,
                        "lower": lower, "upper": upper, "observations": 2,
                    })
                )
            reducer = FancyFitnessScaleStudyAnalyzer(
                experiment_groups={"setting": {"a": "setting/a", "b": "setting/b"}}
            )
            experiment = OptimizationExperiment(
                target_runs=1, problem=_Problem(),
                experiment_analyzers=[WithComputedBounds(_Fancy())],
            )
            with patch("src.runner.load_experiment", return_value=experiment):
                run_study_analyzers(Study(name="test", analyzers=[reducer]), study_dir, experiment_dirs)

            scales = json.loads((study_dir / "analysis" / "fancy_fitness_scales.json").read_text())
            scale = scales["settings"]["setting"]
            self.assertEqual(scale["observed_lower_bounds"], [-2, 3])
            self.assertEqual(scale["observed_upper_bounds"], [5, 10])
            self.assertEqual(scale["objective_observations"], 4)
            for experiment_dir in experiment_dirs:
                self.assertEqual(json.loads((experiment_dir / "received_scale.json").read_text()), scale)

    def test_dependent_task_filter_retains_analyzer_index(self):
        experiment = OptimizationExperiment(
            target_runs=1, problem=_Problem(),
            experiment_analyzers=[_Fancy(), WithComputedBounds(_Fancy())],
        )
        with patch("src.runner.load_experiment", return_value=experiment):
            early = experiment_analysis_tasks(Path("/tmp/test/setting/a"), bound_dependent=False)
            late = experiment_analysis_tasks(Path("/tmp/test/setting/a"), bound_dependent=True)
        self.assertEqual([task.analyzer_index for task in early], [0])
        self.assertEqual([task.analyzer_index for task in late], [1])

    def test_backfill_only_missing_bounds_from_completed_runs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            experiment_dir = Path(temporary_directory) / "setting" / "a"
            for number in (1, 2):
                run_dir = experiment_dir / f"run-{number}"
                (run_dir / "analysis").mkdir(parents=True)
                (run_dir / "status.json").write_text('{"status":"complete"}')
                (run_dir / "trace.jsonl").write_text(
                    '{"current_solutions":[[1,2]]}\n'
                )
            existing = experiment_dir / "run-1" / "analysis" / "objective_bounds.json"
            existing.write_text('{"sentinel":true}')
            experiment = OptimizationExperiment(
                target_runs=2, problem=_Problem(),
                run_analyzers=[ComputedObjectiveBoundsRunAnalyzer()],
            )
            with patch("src.runner.load_experiment", return_value=experiment):
                tasks = computed_run_bounds_tasks([experiment_dir])
                self.assertEqual([task.run_dir.name for task in tasks], ["run-2"])
                backfill_computed_run_bounds([experiment_dir])
            self.assertEqual(json.loads(existing.read_text()), {"sentinel": True})
            self.assertEqual(
                json.loads((experiment_dir / "run-2" / "analysis" / "objective_bounds.json").read_text())["lower"],
                [1, 2],
            )


if __name__ == "__main__":
    unittest.main()
