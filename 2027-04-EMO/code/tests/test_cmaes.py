from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from src.experiment import RunContext
from src.problems import RhoMNKLandscapeProblem, SphereProblem, ZDT1Problem
from src.solvers import CMAESOptimizer, available_solvers
from src.solvers.cmaes import adapt_distribution, adaptation_parameters, expected_normal_norm


class CMAESOptimizerTests(unittest.TestCase):
    def test_scalar_cma_es_records_best_solution(self) -> None:
        problem = SphereProblem(dimension=3, lower_bound=-5.0, upper_bound=5.0)
        optimizer = CMAESOptimizer(
            population_size=10,
            parent_count=5,
            initial_mean=[4.0, 4.0, 4.0],
            initial_sigma=1.0,
        )
        context = RunContext(
            run_id="test-run",
            run_index=0,
            seed=123,
            run_dir=Path("."),
            rng=np.random.default_rng(123),
        )

        result = optimizer.run(problem, context, max_iterations=12)

        self.assertEqual(len(result.steps), 12)
        self.assertEqual(result.metadata["optimizer"], "a_cma_es")
        self.assertLess(result.metadata["best_value"], 48.0)
        self.assertEqual(result.metadata["evaluations"], 120)

    def test_multi_objective_cma_es_records_archive_and_samples(self) -> None:
        problem = ZDT1Problem(dimension=5)
        optimizer = CMAESOptimizer(
            population_size=12,
            parent_count=6,
            initial_sigma=0.25,
            max_archive_size=20,
        )
        context = RunContext(
            run_id="test-run",
            run_index=0,
            seed=456,
            run_dir=Path("."),
            rng=np.random.default_rng(456),
        )

        result = optimizer.run(problem, context, max_iterations=5)

        self.assertEqual(len(result.steps), 5)
        self.assertEqual(result.metadata["optimizer"], "a_cma_es")
        self.assertEqual(result.metadata["evaluations"], 60)
        self.assertGreater(result.metadata["archive_size"], 0)
        self.assertLessEqual(result.metadata["archive_size"], 20)
        self.assertEqual(len(result.metadata["samples"]), 60)
        for entry in result.metadata["archive"]:
            self.assertEqual(len(entry["objectives"]), 2)

    def test_binary_multi_objective_cma_es_thresholds_solutions(self) -> None:
        problem = RhoMNKLandscapeProblem(
            dimension=8,
            objective_count=2,
            epistasis_k=2,
            rho=0.25,
            seed=789,
        )
        optimizer = CMAESOptimizer(
            population_size=12,
            parent_count=6,
            initial_sigma=0.35,
            max_archive_size=30,
        )
        context = RunContext(
            run_id="test-run",
            run_index=0,
            seed=789,
            run_dir=Path("."),
            rng=np.random.default_rng(789),
        )

        result = optimizer.run(problem, context, max_iterations=5)

        self.assertEqual(result.metadata["variable_handling"], "threshold_binary")
        for step in result.steps:
            for solution in step.current_solutions:
                vector = np.asarray(solution)
                self.assertTrue(np.all((vector == 0) | (vector == 1)))

    def test_cma_es_is_registered(self) -> None:
        names = {solver.name for solver in available_solvers()}

        self.assertIn("a_cma_es", names)

    def test_step_size_update_is_bounded_when_path_is_extreme(self) -> None:
        dimension = 8
        weights = np.array([1.0])
        parameters = adaptation_parameters(dimension, effective_parent_count=1.0)

        _, _, _, sigma = adapt_distribution(
            covariance=np.eye(dimension),
            evolution_path_sigma=np.full(dimension, 1e308),
            evolution_path_covariance=np.zeros(dimension),
            sigma=0.35,
            weighted_step=np.zeros(dimension),
            selected_steps=np.zeros((1, dimension)),
            weights=weights,
            parameters=parameters,
            chi_n=expected_normal_norm(dimension),
            iteration=1,
            old_mean=np.full(dimension, 0.5),
            mean=np.full(dimension, 0.5),
            min_sigma=1e-12,
            max_sigma=1.0,
        )

        self.assertEqual(sigma, 1.0)


if __name__ == "__main__":
    unittest.main()
