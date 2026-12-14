from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.problems import DBMOPPProblem
from src.analyzers.study_level import load_archive_hypervolumes


INSTANCE_DIR = Path(__file__).resolve().parents[1] / "exp" / "emo_study_adv2" / "dbmopp_instances"


class DBMOPPProblemTests(unittest.TestCase):
    def test_all_generated_instances_are_evaluable_and_bounded(self) -> None:
        paths = sorted(INSTANCE_DIR.glob("dbmopp_*.json"))
        self.assertEqual(len(paths), 20)
        for path in paths:
            with self.subTest(path=path.name):
                instance = json.loads(path.read_text(encoding="utf-8"))
                problem = DBMOPPProblem(instance=instance)
                self.assertEqual(problem.dimension, 10)
                self.assertEqual(problem.objectives_minimize, [True, True])
                self.assertEqual(problem.metadata["objective_upper_bounds"], [np.sqrt(8)] * 2)
                for candidate in (np.zeros(10), np.ones(10), -np.ones(10)):
                    values = problem.evaluate(candidate)
                    self.assertEqual(values.shape, (2,))
                    self.assertTrue(np.all(np.isfinite(values)))
                    self.assertTrue(np.all(values >= 0))
                    self.assertTrue(np.all(values <= np.sqrt(8)))
                self.assertEqual(problem.to_json()["instance"], instance)

    def test_projection_and_nearest_attractor(self) -> None:
        instance = json.loads((INSTANCE_DIR / "dbmopp_l0_d0.json").read_text())
        problem = DBMOPPProblem(instance=instance)
        candidate = np.arange(10, dtype=float) / 10.0
        pi1 = np.asarray(instance["pi1"], dtype=bool)
        pi2 = np.asarray(instance["pi2"], dtype=bool)
        point = np.array([candidate[pi1].mean(), candidate[pi2].mean()])
        expected = [
            min(np.linalg.norm(point - np.asarray(location)) for location in locations)
            for locations in instance["attractors"]
        ]
        np.testing.assert_allclose(problem.evaluate(candidate), expected)

    def test_archive_hypervolume_uses_dbmopp_minimization_reference(self) -> None:
        instance = json.loads((INSTANCE_DIR / "dbmopp_l0_d0.json").read_text())
        problem = DBMOPPProblem(instance=instance)
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run-1"
            run_dir.mkdir()
            (run_dir / "status.json").write_text(json.dumps({"status": "complete"}))
            (run_dir / "result.json").write_text(
                json.dumps({"metadata": {"archive": [{"objectives": [1.0, 1.0]}]}})
            )
            values = load_archive_hypervolumes(Path(directory), problem.to_json())
        self.assertEqual(len(values), 1)
        self.assertAlmostEqual(values[0], (np.sqrt(8) - 1) ** 2)


if __name__ == "__main__":
    unittest.main()
