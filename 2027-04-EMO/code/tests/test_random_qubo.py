from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.experiment import RunContext
from src.problems import RandomQUBOProblem
from src.problems.registry import PROBLEM_CLASSES
from src.solvers import PymooGAOptimizer, PySwarmsBinaryPSOOptimizer


class RandomQUBOTests(unittest.TestCase):
    def test_reproducible_upper_triangle_and_gaussian_scale(self):
        first = RandomQUBOProblem(dimension=8, seed=12)
        second = RandomQUBOProblem(dimension=8, seed=12)
        different = RandomQUBOProblem(dimension=8, seed=13)
        scaled = RandomQUBOProblem(dimension=8, seed=12, weight_std=2)
        np.testing.assert_array_equal(first.qubo_matrix, second.qubo_matrix)
        np.testing.assert_array_equal(np.tril(first.qubo_matrix), np.zeros((8, 8)))
        self.assertFalse(np.array_equal(first.qubo_matrix, different.qubo_matrix))
        np.testing.assert_array_equal(scaled.qubo_matrix, 2 * first.qubo_matrix)
        self.assertTrue(np.any(first.qubo_matrix < 0))
        self.assertTrue(np.any(first.qubo_matrix > 0))

    def test_interactions_counted_once_and_zero_linear_terms(self):
        problem = RandomQUBOProblem(dimension=3, seed=5)
        self.assertEqual(problem.evaluate([1, 0, 1]), problem.qubo_matrix[0, 2])
        self.assertEqual(problem.evaluate([0, 0, 0]), 0)
        for candidate in np.eye(3, dtype=int):
            self.assertEqual(problem.evaluate(candidate), 0)
        self.assertAlmostEqual(problem.evaluate([1, 1, 1]), float(problem.qubo_matrix.sum()))
        self.assertEqual(RandomQUBOProblem(dimension=1).evaluate([1]), 0)
        self.assertEqual(RandomQUBOProblem(dimension=3, weight_std=0).evaluate([1, 1, 1]), 0)

    def test_validation_and_serialization(self):
        for dimension in (0, -1, 2.5, True):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                RandomQUBOProblem(dimension=dimension)
        for weight_std in (-1, np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "weight_std"):
                RandomQUBOProblem(weight_std=weight_std)
        problem = RandomQUBOProblem(dimension=3)
        for candidate in ([1, 0], [1, 0.5, 0], [2, 0, 0], [np.nan, 0, 0]):
            with self.assertRaises(ValueError):
                problem.evaluate(candidate)
        saved = json.loads(json.dumps(problem.to_json()))
        np.testing.assert_array_equal(saved["qubo_matrix"], problem.qubo_matrix)
        self.assertEqual(saved["metadata"]["weight_mean"], 0)
        self.assertEqual(saved["variable_type"], "binary")
        self.assertTrue(problem.minimize)
        self.assertIsNone(problem.best_result())
        self.assertIn(RandomQUBOProblem, PROBLEM_CLASSES)

    def test_population_backends_accept_problem(self):
        problem = RandomQUBOProblem(dimension=8, seed=4)
        for optimizer in (PymooGAOptimizer(population_size=8, eliminate_duplicates=False),
                          PySwarmsBinaryPSOOptimizer(population_size=8)):
            with self.subTest(optimizer=optimizer.name), tempfile.TemporaryDirectory() as directory:
                context = RunContext(run_id="qubo", run_index=0, seed=7,
                                     run_dir=Path(directory), rng=np.random.default_rng(7))
                result = optimizer.run(problem, context, 3)
                self.assertEqual(len(result.steps), 3)
                self.assertEqual(result.metadata["evaluations"], 24)
                for sample in result.metadata["samples"]:
                    self.assertEqual(sample["objectives"], [problem.evaluate(sample["solution"])])


if __name__ == "__main__":
    unittest.main()
