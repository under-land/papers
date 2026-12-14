from __future__ import annotations

import sys
from pathlib import Path
import unittest

import dill
import numpy as np

from src.problems import BBOBPairProblem


STUDY_DIR = Path(__file__).resolve().parents[1] / "exp" / "emo_study_adv2"


class BBOBPairTests(unittest.TestCase):
    def test_transforms_are_reproducible_and_scores_bounded(self) -> None:
        problem = BBOBPairProblem(function_ids=(1, 3), transform_seeds=(17, 19))
        duplicate = BBOBPairProblem(function_ids=(1, 3), transform_seeds=(17, 19))
        self.assertEqual(problem.to_json(), duplicate.to_json())
        for matrix, offset in zip(problem._maps, problem._offsets):
            np.testing.assert_allclose(matrix @ matrix.T, np.eye(8))
            self.assertTrue(np.all(np.abs(offset) <= 0.8))
        for candidate in (np.zeros(8), np.full(8, -4.0), np.full(8, 4.0)):
            values = problem.evaluate(candidate)
            self.assertEqual(values.shape, (2,))
            self.assertTrue(np.all(values >= 0.0))
            self.assertTrue(np.all(values < 1.0))
            np.testing.assert_allclose(values, duplicate.evaluate(candidate))

    def test_all_twenty_pairs_are_registered_for_three_algorithms(self) -> None:
        sys.path.insert(0, str(STUDY_DIR))
        from exp.emo_study_adv2.common import BBOB_PAIR_PROBLEMS, configured_experiment

        self.assertEqual(len(BBOB_PAIR_PROBLEMS), 20)
        for name, *_ in BBOB_PAIR_PROBLEMS:
            for algorithm in ("a_cmaes", "nsga2", "moead"):
                with self.subTest(name=name, algorithm=algorithm):
                    self.assertTrue((STUDY_DIR / name / algorithm / "setup.py").exists())
                    experiment = configured_experiment(f"{name}_{algorithm}")
                    self.assertEqual(experiment.problem.objectives_minimize, [True, True])
                    self.assertEqual(experiment.problem.metadata["objective_upper_bounds"], [1.0, 1.0])
                    self.assertEqual(experiment.optimizer.population_size, 20)
                    self.assertEqual(experiment.max_iterations, 50)

    def test_experiment_can_be_saved_and_reloaded_with_dill(self) -> None:
        sys.path.insert(0, str(STUDY_DIR))
        from exp.emo_study_adv2.common import configured_experiment

        experiment = configured_experiment("bbob_pair_01_03_a_cmaes")
        candidate = np.linspace(-2.0, 2.0, experiment.problem.dimension)
        expected = experiment.problem.evaluate(candidate)
        restored = dill.loads(dill.dumps(experiment))
        self.assertNotIn("_functions", restored.problem.__dict__)
        self.assertEqual(restored.problem.to_json(), experiment.problem.to_json())
        np.testing.assert_allclose(restored.problem.evaluate(candidate), expected)
        self.assertEqual(len(restored.problem._functions), 2)


if __name__ == "__main__":
    unittest.main()
