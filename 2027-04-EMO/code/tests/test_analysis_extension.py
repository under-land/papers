from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from concurrent.futures import Future

from src.analysis_extension import (
    AnalysisExtension,
    equivalent_saved_settings,
    run_existing_analysis,
)


class DummyAnalyzer:
    def __init__(self, name: str, level: str) -> None:
        self.name = name
        self.level = level

    def to_json(self) -> dict:
        return {"name": self.name, "level": self.level}


class AnalysisExtensionTests(unittest.TestCase):
    def test_historic_settings_allow_only_float_round_trip_noise(self) -> None:
        saved = {"problem": {"offsets": [0.24442132228921754]}, "seed": 17}
        current = {"problem": {"offsets": [0.24442132228921765]}, "seed": 17}
        self.assertTrue(equivalent_saved_settings(saved, current))
        self.assertFalse(equivalent_saved_settings(
            saved, {"problem": {"offsets": [0.244422]}, "seed": 17}
        ))
        self.assertFalse(equivalent_saved_settings(
            saved, {"problem": {"offsets": [0.24442132228921765]}, "seed": 18}
        ))
        self.assertFalse(equivalent_saved_settings(
            saved, {"problem": {"offsets": [0.24442132228921765]}, "seed": 17, "new": True}
        ))

    def test_rejects_duplicate_or_misplaced_analyzers(self) -> None:
        with self.assertRaises(ValueError):
            AnalysisExtension("../unsafe")
        with self.assertRaises(ValueError):
            AnalysisExtension("example", run_analyzers=[DummyAnalyzer("x", "setup")])
        with self.assertRaises(ValueError):
            AnalysisExtension("example", run_analyzers=[DummyAnalyzer("x", "run"), DummyAnalyzer("x", "run")])

    def test_dry_run_and_checkpoint_without_original_runner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            study = Path(directory) / "study"
            experiment = study / "setting" / "experiment"
            experiment.mkdir(parents=True)
            (experiment / "setup.py").write_text("# historical setup\n", encoding="utf-8")
            re_setup = Path(directory) / "re_setup.py"
            re_setup.write_text("# extension setup\n", encoding="utf-8")
            plan = AnalysisExtension("example")
            with (
                patch("src.analysis_extension.load_extension", return_value=plan),
                patch("src.analysis_extension.completed_experiment"),
                patch("src.analysis_extension.ExperimentRunner.discover_experiments", return_value=[experiment]),
            ):
                preview = run_existing_analysis(study, re_setup, dry_run=True)
                self.assertEqual(preview["planned_tasks"], 0)
                self.assertFalse((study / "analysis").exists())
                result = run_existing_analysis(study, re_setup)
                self.assertEqual(result["completed_tasks"], 0)
                self.assertTrue(Path(result["progress"]).is_file())
                resumed = run_existing_analysis(study, re_setup)
                self.assertEqual(resumed["completed_tasks"], 0)
                re_setup.write_text("# changed extension setup\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "attempt changed"):
                    run_existing_analysis(study, re_setup)

    def test_schedules_only_extension_analyzers_in_level_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            study = Path(directory) / "study"
            line = study / "setting"
            experiment = line / "experiment"
            run = experiment / "run-001"
            run.mkdir(parents=True)
            (line / "setup.py").write_text("# line\n", encoding="utf-8")
            (experiment / "setup.py").write_text("# experiment\n", encoding="utf-8")
            re_setup = Path(directory) / "re_setup.py"
            re_setup.write_text("# extension\n", encoding="utf-8")
            bounded = DummyAnalyzer("bounded", "experiment")
            bounded.requires_computed_bounds = True
            provider = DummyAnalyzer("bounds", "study")
            provider.provides_computed_bounds = True
            plan = AnalysisExtension(
                "example",
                setup_analyzers=[DummyAnalyzer("setup", "setup")],
                run_analyzers=[DummyAnalyzer("run", "run")],
                experiment_analyzers=[DummyAnalyzer("early", "experiment"), bounded],
                line_analyzers=[DummyAnalyzer("line", "line")],
                study_analyzers=[provider, DummyAnalyzer("late", "study")],
            )
            observed = []

            class InlineExecutor:
                def __init__(self, **_kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return False

                def submit(self, function, task, path):
                    future = Future()
                    observed.append((task.level, task.analyzer_index, task.scope))
                    future.set_result(None)
                    return future

            with (
                patch("src.analysis_extension.load_extension", return_value=plan),
                patch("src.analysis_extension.completed_experiment"),
                patch("src.analysis_extension.completed_run_dirs", return_value=[run]),
                patch("src.analysis_extension.ExperimentRunner.discover_experiments", return_value=[experiment]),
                patch("src.analysis_extension.ProcessPoolExecutor", InlineExecutor),
            ):
                result = run_existing_analysis(study, re_setup)
                self.assertEqual(result["planned_tasks"], 7)
                self.assertEqual([level for level, _, _ in observed], [
                    "setup", "run", "experiment", "study", "experiment", "line", "study",
                ])
                observed.clear()
                run_existing_analysis(study, re_setup)
                self.assertEqual(observed, [])


if __name__ == "__main__":
    unittest.main()
