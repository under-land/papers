from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.analyzers.obn import WholePopulationGenomeSpotDetector
from src.experiment import RunContext
from src.problems.discrete import BinaryOneMaxProblem, RhoMNKLandscapeProblem
from src.solvers import PymooGAOptimizer, PySwarmsBinaryPSOOptimizer


def context(directory, seed=17, shared=None):
    return RunContext(run_id="test", run_index=0, seed=seed, run_dir=Path(directory),
                      rng=np.random.default_rng(seed), shared_inputs=shared or {})


class ExternalScalarSolverTests(unittest.TestCase):
    def test_matches_direct_backend_runs(self):
        from pymoo.algorithms.soo.nonconvex.ga import GA
        from pymoo.operators.crossover.hux import HUX
        from pymoo.operators.mutation.bitflip import BitflipMutation
        from pymoo.operators.sampling.rnd import BinaryRandomSampling
        from pyswarms.discrete.binary import BinaryPSO
        from src.solvers.pymoo_wrappers import AlicePymooProblem

        problem = BinaryOneMaxProblem(dimension=12)
        with tempfile.TemporaryDirectory() as directory:
            result = PymooGAOptimizer(population_size=8).run(problem, context(directory), 3)
            ga = GA(pop_size=8, sampling=BinaryRandomSampling(), crossover=HUX(),
                    mutation=BitflipMutation())
            ga.setup(AlicePymooProblem(problem), termination=("n_gen", 3), seed=17, verbose=False)
            for step in result.steps:
                ga.next()
                np.testing.assert_array_equal(step.current_solutions, ga.pop.get("X"))
                self.assertEqual(step.evaluation_count, ga.evaluator.n_eval)

            result = PySwarmsBinaryPSOOptimizer(population_size=8).run(problem, context(directory), 3)
            state = np.random.get_state()
            try:
                np.random.seed(17)
                pso = BinaryPSO(n_particles=8, dimensions=12,
                                options=dict(c1=1.5, c2=1.5, w=0.7, k=8, p=2))
                seen = []
                def objective(population):
                    seen.append(population.copy())
                    return -np.sum(population, axis=1).astype(float)
                cost, solution = pso.optimize(objective, iters=3, verbose=False)
            finally:
                np.random.set_state(state)
            np.testing.assert_array_equal([s.current_solutions for s in result.steps], seen)
            self.assertEqual(result.metadata["archive"][0],
                             {"solution": solution.tolist(), "objectives": [-float(cost)]})

    def test_binary_populations_reproducible_and_usable_by_obn(self):
        problem = BinaryOneMaxProblem(dimension=12)
        initial = np.random.default_rng(3).integers(0, 2, (8, 12))
        for optimizer in (PymooGAOptimizer(population_size=8, eliminate_duplicates=False),
                          PySwarmsBinaryPSOOptimizer(population_size=8)):
            with self.subTest(optimizer=optimizer.name), tempfile.TemporaryDirectory() as directory:
                shared = {"initial_population": initial.tolist()}
                first = optimizer.run(problem, context(directory, shared=shared), 4)
                second = optimizer.run(problem, context(directory, shared=shared), 4)
                self.assertEqual(first.to_json(), second.to_json())
                self.assertEqual([s.evaluation_count for s in first.steps], [8, 16, 24, 32])
                self.assertEqual(first.metadata["evaluations"], 32)
                self.assertEqual(len(first.metadata["samples"]), 32)
                np.testing.assert_array_equal(
                    sorted(map(tuple, first.steps[0].current_solutions)), sorted(map(tuple, initial)))
                for step in first.steps:
                    self.assertEqual(np.asarray(step.current_solutions).shape, (8, 12))
                    self.assertTrue(np.all(np.isin(step.current_solutions, [0, 1])))
                for sample in first.metadata["samples"] + first.metadata["archive"]:
                    self.assertEqual(sample["objectives"], [problem.evaluate(sample["solution"])])
                observations = WholePopulationGenomeSpotDetector().detect(
                    first.to_json()["steps"], problem, Path(directory), {"run_id": "test", "run_index": 0})
                self.assertEqual(len(observations), 4)

    def test_pso_records_evaluated_swarm_and_restores_rng_on_error(self):
        class RecordingProblem(BinaryOneMaxProblem):
            def evaluate(self, solution):
                seen.append(solution.copy())
                if fail:
                    raise RuntimeError("evaluation failed")
                return super().evaluate(solution)

        optimizer = PySwarmsBinaryPSOOptimizer(population_size=8)
        with tempfile.TemporaryDirectory() as directory:
            for fail in (False, True):
                seen = []
                before = np.random.get_state()
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
                        optimizer.run(RecordingProblem(dimension=12), context(directory), 3)
                else:
                    result = optimizer.run(RecordingProblem(dimension=12), context(directory), 3)
                    np.testing.assert_array_equal(
                        np.asarray([s.current_solutions for s in result.steps]), np.asarray(seen).reshape(3, 8, 12))
                after = np.random.get_state()
                self.assertEqual(before[0], after[0])
                np.testing.assert_array_equal(before[1], after[1])
                self.assertEqual(before[2:], after[2:])

    def test_minimization_empty_runs_and_invalid_inputs(self):
        for optimizer in (PymooGAOptimizer(population_size=8),
                          PySwarmsBinaryPSOOptimizer(population_size=8)):
            with self.subTest(optimizer=optimizer.name), tempfile.TemporaryDirectory() as directory:
                problem = BinaryOneMaxProblem(dimension=12, minimize=True)
                result = optimizer.run(problem, context(directory), 3)
                best = min(s["objectives"][0] for s in result.metadata["samples"])
                self.assertEqual(result.metadata["archive"][0]["objectives"], [best])
                empty = optimizer.run(problem, context(directory), 0)
                self.assertEqual(empty.steps, [])
                self.assertEqual(empty.metadata["evaluations"], 0)
                with self.assertRaisesRegex(ValueError, "single objective"):
                    optimizer.run(RhoMNKLandscapeProblem(dimension=8), context(directory), 2)
                with self.assertRaisesRegex(ValueError, "only 0 and 1"):
                    optimizer.run(problem, context(directory, shared={"initial_population": [[2] * 12] * 8}), 2)


if __name__ == "__main__":
    unittest.main()
