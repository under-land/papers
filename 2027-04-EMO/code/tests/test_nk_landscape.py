from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from src.experiment import RunContext
from src.problems import NKLandscapeProblem, RhoMNKLandscapeProblem
from src.solvers import MultiObjectiveEvolutionaryOptimizer


class NKLandscapeProblemTests(unittest.TestCase):
    def test_same_seed_reproduces_fitness_values(self) -> None:
        first = NKLandscapeProblem(dimension=8, epistasis_k=2, seed=123)
        second = NKLandscapeProblem(dimension=8, epistasis_k=2, seed=123)
        candidate = np.array([1, 0, 1, 1, 0, 0, 1, 0])

        self.assertEqual(first.evaluate(candidate), second.evaluate(candidate))

    def test_different_seed_changes_landscape(self) -> None:
        first = NKLandscapeProblem(dimension=8, epistasis_k=2, seed=123)
        second = NKLandscapeProblem(dimension=8, epistasis_k=2, seed=456)
        candidate = np.array([1, 0, 1, 1, 0, 0, 1, 0])

        self.assertNotEqual(first.evaluate(candidate), second.evaluate(candidate))

    def test_exact_best_matches_enumeration_for_small_problem(self) -> None:
        problem = NKLandscapeProblem(dimension=5, epistasis_k=1, seed=789)

        best_solution = problem.best_solution()
        best_result = problem.best_result()

        self.assertIsNotNone(best_solution)
        self.assertIsNotNone(best_result)
        self.assertEqual(problem.evaluate(best_solution), best_result)

    def test_invalid_epistasis_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            NKLandscapeProblem(dimension=4, epistasis_k=4)


class RhoMNKLandscapeProblemTests(unittest.TestCase):
    def test_same_seed_reproduces_objective_values(self) -> None:
        first = RhoMNKLandscapeProblem(
            dimension=8,
            objective_count=2,
            epistasis_k=2,
            rho=0.5,
            seed=123,
        )
        second = RhoMNKLandscapeProblem(
            dimension=8,
            objective_count=2,
            epistasis_k=2,
            rho=0.5,
            seed=123,
        )
        candidate = np.array([1, 0, 1, 1, 0, 0, 1, 0])

        np.testing.assert_allclose(first.evaluate(candidate), second.evaluate(candidate))

    def test_rho_mnk_is_binary_multi_objective_maximization(self) -> None:
        problem = RhoMNKLandscapeProblem(
            dimension=6,
            objective_count=2,
            epistasis_k=1,
            rho=0.0,
            seed=456,
        )

        sample = problem.sample_solution(np.random.default_rng(1))
        objectives = problem.evaluate(sample)

        self.assertEqual(problem.variable_type, "binary")
        self.assertEqual(objectives.shape, (2,))
        self.assertEqual(problem.objectives_minimize, [False, False])
        self.assertTrue(np.all((0.0 <= objectives) & (objectives <= 1.0)))

    def test_binary_moea_keeps_rho_mnk_population_binary(self) -> None:
        problem = RhoMNKLandscapeProblem(
            dimension=8,
            objective_count=2,
            epistasis_k=2,
            rho=0.25,
            seed=789,
        )
        optimizer = MultiObjectiveEvolutionaryOptimizer(
            population_size=10,
            offspring_size=10,
            mutation_probability=0.2,
            max_archive_size=30,
        )
        context = RunContext(
            run_id="test-run",
            run_index=0,
            seed=42,
            run_dir=Path("."),
            rng=np.random.default_rng(42),
        )

        result = optimizer.run(problem, context, max_iterations=4)
        final_population = result.steps[-1].current_solutions

        self.assertEqual(len(final_population), 10)
        for solution in final_population:
            vector = np.asarray(solution)
            self.assertTrue(np.all((vector == 0) | (vector == 1)))


if __name__ == "__main__":
    unittest.main()
