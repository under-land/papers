from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.experiment import RunContext
from src.problems.base import MultiObjectiveProblem
from src.solvers import MGDAOptimizer, PymooMOEADOptimizer, PymooNSGAIIOptimizer


class BiSphereProblem(MultiObjectiveProblem):
    def __init__(self, *, binary: bool = False, mixed_directions: bool = False) -> None:
        super().__init__(
            name="binary_bisphere" if binary else "bisphere",
            dimension=4,
            lower_bound=0.0 if binary else -2.0,
            upper_bound=1.0 if binary else 2.0,
            objective_count=2,
            objectives_minimize=[True, not mixed_directions],
            metadata={"variable_type": "binary"} if binary else {},
        )

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        return np.asarray([
            np.sum((solution - 0.25) ** 2),
            np.sum((solution - 0.75) ** 2),
        ])


def context(seed: int, directory: str) -> RunContext:
    return RunContext(
        run_id=f"test-{seed}",
        run_index=0,
        seed=seed,
        run_dir=Path(directory),
        rng=np.random.default_rng(seed),
    )


class ExternalMultiObjectiveSolverTests(unittest.TestCase):
    def test_nsga_ii_is_deterministic_and_records_provenance(self) -> None:
        optimizer = PymooNSGAIIOptimizer(population_size=8)
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            result_a = optimizer.run(BiSphereProblem(), context(17, first), 3)
            result_b = optimizer.run(BiSphereProblem(), context(17, second), 3)
        self.assertEqual(result_a.to_json(), result_b.to_json())
        self.assertEqual(len(result_a.steps), 3)
        self.assertEqual(result_a.metadata["backend"], "pymoo")
        self.assertEqual(result_a.metadata["implementation"], "pymoo.algorithms.moo.nsga2.NSGA2")

    def test_nsga_ii_uses_binary_operators_for_binary_problems(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = PymooNSGAIIOptimizer(population_size=8).run(
                BiSphereProblem(binary=True), context(5, directory), 2
            )
        self.assertEqual(result.metadata["variable_mode"], "binary")
        for sample in result.metadata["samples"]:
            self.assertTrue(set(sample["solution"]).issubset({0, 1}))

    def test_pymoo_adapter_restores_original_objective_directions(self) -> None:
        problem = BiSphereProblem(mixed_directions=True)
        with tempfile.TemporaryDirectory() as directory:
            result = PymooNSGAIIOptimizer(population_size=8).run(
                problem, context(9, directory), 2
            )
        for entry in result.metadata["archive"]:
            expected = problem.evaluate(entry["solution"])
            np.testing.assert_allclose(entry["objectives"], expected)

    def test_moead_reports_one_step_per_generation(self) -> None:
        optimizer = PymooMOEADOptimizer(population_size=8, neighborhood_size=4)
        with tempfile.TemporaryDirectory() as directory:
            result = optimizer.run(BiSphereProblem(), context(11, directory), 3)
        self.assertEqual(len(result.steps), 3)
        self.assertEqual(result.metadata["backend"], "pymoo")
        self.assertEqual(len(result.metadata["reference_directions"]), 8)
        self.assertEqual(result.steps[-1].evaluation_count, result.metadata["evaluations"])

    def test_mgda_is_deterministic_and_rejects_binary_problems(self) -> None:
        optimizer = MGDAOptimizer(learning_rate=0.05, mgda_max_iterations=20)
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            result_a = optimizer.run(BiSphereProblem(), context(23, first), 3)
            result_b = optimizer.run(BiSphereProblem(), context(23, second), 3)
        self.assertEqual(result_a.to_json(), result_b.to_json())
        self.assertEqual(len(result_a.steps), 3)
        self.assertEqual(result_a.steps[-1].evaluation_count, result_a.metadata["evaluations"])
        self.assertEqual(result_a.metadata["evaluations"], optimizer.population_size * 3)
        self.assertEqual(len(result_a.metadata["samples"]), optimizer.population_size * 3)
        self.assertEqual(result_a.metadata["gradient_estimator"], "population_least_squares")
        self.assertEqual(result_a.metadata["backend"], "torchjd")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "continuous"):
                optimizer.run(BiSphereProblem(binary=True), context(23, directory), 1)


if __name__ == "__main__":
    unittest.main()
