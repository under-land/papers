"""Retention changes storage, never the seeded optimization trajectory."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from src.analyzers.candidate_cooccurrence import CandidateCooccurrenceAnalyzer, cooccurrence_data
from src.analyzers.computed_bounds import ComputedObjectiveBoundsRunAnalyzer
from src.experiment import OptimizationExperiment, RunContext
from src.plotting import load_alice_curve, load_problem
from src.problems import BinaryOneMaxProblem
from src.problems.base import MultiObjectiveProblem
from src.repetition import repeat_run
from src.solvers import PymooGAOptimizer, PymooNSGAIIOptimizer, PySwarmsBinaryPSOOptimizer
from src.storage import load_run_result, read_json, save_run_result, save_run_start


def context(root, name="run-a", **kwargs):
    return RunContext(name, 0, 42, root / name, np.random.default_rng(42), **kwargs)


class RecordingStorageTests(unittest.TestCase):
    def test_sparse_multiobjective_fitness_uses_original_mixed_directions(self):
        class MixedProblem(MultiObjectiveProblem):
            def objectives(self, solution):
                return np.asarray([np.sum(solution ** 2), np.sum((solution - 1) ** 2)])

        problem = MixedProblem(name="mixed", dimension=3, lower_bound=-2, upper_bound=2,
                               objective_count=2, objectives_minimize=[True, False])
        optimizer = PymooNSGAIIOptimizer(population_size=6)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            full = optimizer.run(problem, context(root), 7)
            sparse = OptimizationExperiment(
                target_runs=1, problem=problem, optimizer=optimizer, max_iterations=7,
                save_every_generations=4, save_evaluated_samples=False,
            ).run(context(root))
            history = sparse.metadata["fitness_history"]
            self.assertEqual(history["objectives_minimize"], [True, False])
            for step, (_iteration, _evaluations, fitnesses) in zip(full.steps, history["steps"]):
                np.testing.assert_allclose(fitnesses, [problem.evaluate(x) for x in step.current_solutions])
            self.assertEqual([s.to_json() for s in sparse.steps],
                             [full.steps[i].to_json() for i in (0, 4, 6)])

    def test_ga_and_pso_retention_preserve_every_seeded_update_and_fitness(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            problem = BinaryOneMaxProblem(dimension=8)
            for optimizer in (PymooGAOptimizer(population_size=6, eliminate_duplicates=False),
                              PySwarmsBinaryPSOOptimizer(population_size=6)):
                full = optimizer.run(problem, context(root), 10)
                experiment = OptimizationExperiment(
                    target_runs=1, problem=problem, optimizer=optimizer, max_iterations=10,
                    save_every_generations=4, save_evaluated_samples=False,
                )
                sparse = experiment.run(context(root))
                self.assertEqual([s.iteration for s in sparse.steps], [0, 4, 8, 9])
                self.assertEqual([s.to_json() for s in sparse.steps],
                                 [full.steps[i].to_json() for i in (0, 4, 8, 9)])
                self.assertEqual(sparse.metadata["archive"], full.metadata["archive"])
                self.assertEqual(sparse.metadata["evaluations"], full.metadata["evaluations"])
                self.assertNotIn("samples", sparse.metadata)
                expected = [[s.iteration, s.evaluation_count,
                             [problem.evaluate(x) for x in s.current_solutions]] for s in full.steps]
                self.assertEqual(sparse.metadata["fitness_history"]["steps"], expected)

    def test_two_hundred_generations_save_fifty_one_populations(self):
        with tempfile.TemporaryDirectory() as temporary:
            experiment = OptimizationExperiment(
                target_runs=1, problem=BinaryOneMaxProblem(dimension=4),
                optimizer=PymooGAOptimizer(population_size=4, eliminate_duplicates=False),
                max_iterations=200, save_every_generations=4, save_evaluated_samples=False,
            )
            result = experiment.run(context(Path(temporary)))
            self.assertEqual([s.iteration for s in result.steps], [*range(0, 200, 4), 199])
            self.assertEqual(len(result.metadata["fitness_history"]["steps"]), 200)
            self.assertEqual(result.metadata["evaluations"], 800)

    def test_invalid_retention_is_rejected_before_optimization(self):
        for interval in (0, -1, True, 1.5):
            experiment = OptimizationExperiment(target_runs=1, optimizer=object(),
                                                save_every_generations=interval)
            with self.assertRaisesRegex(ValueError, "positive integer"):
                experiment.run(None)

    def test_compact_storage_shares_snapshots_and_survives_relocation_and_repeat(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            root.mkdir()
            setup = root / "setup.py"
            setup.write_text('def setup():\n    raise AssertionError("use the immutable snapshot")\n')
            experiment = OptimizationExperiment(
                target_runs=2, problem=BinaryOneMaxProblem(dimension=8),
                optimizer=PymooGAOptimizer(population_size=6, eliminate_duplicates=False),
                max_iterations=10, save_every_generations=4,
                save_evaluated_samples=False, storage_mode="compact",
            )
            original = None
            for name in ("run-a", "run-b"):
                run_context = context(root, name, shared_inputs={
                    "initial_population": [[0] * 8, [1] * 8, *([[1, 0] * 4] * 4)],
                })
                save_run_start(experiment, run_context, setup)
                result = experiment.run(run_context)
                save_run_result(run_context, result)
                original = result.to_json()
                self.assertEqual(load_run_result(run_context.run_dir).to_json(), original)
                self.assertFalse((run_context.run_dir / "experiment.pkl").exists())
                self.assertFalse((run_context.run_dir / "run_result.pkl").exists())
                self.assertNotIn("steps", json.loads((run_context.run_dir / "result.json").read_text()))
            self.assertEqual(len(list((root / ".alice-artifacts").iterdir())), 1)
            moved = root.with_name("relocated")
            shutil.move(str(root), moved)
            run = moved / "run-a"
            self.assertEqual(read_json(run / "experiment.json"), experiment.to_json())
            self.assertEqual(load_problem(run).dimension, 8)
            self.assertEqual(load_run_result(run).to_json(), original)
            self.assertEqual(len(load_alice_curve(run).current_values), 10)
            self.assertTrue(repeat_run(run, repetitions=1, save_plots=False)["all_match"])
            archive = moved / "archived"
            archive.mkdir()
            shutil.move(str(moved / "run-b"), archive / "run-b")
            self.assertEqual(read_json(archive / "run-b/experiment.json"), experiment.to_json())
            self.assertEqual(load_problem(archive / "run-b").dimension, 8)
            snapshot = next((moved / ".alice-artifacts").iterdir()) / "experiment.json"
            snapshot.write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_json(run / "experiment.json")

    def test_analysis_uses_unsaved_generations_fitness_but_saved_genomes_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            problem = BinaryOneMaxProblem(dimension=2)
            experiment = OptimizationExperiment(target_runs=1, problem=problem)
            run = root / "run-a"
            run.mkdir()
            (run / "status.json").write_text('{"status":"complete","seed":42}')
            (run / "trace.jsonl").write_text(
                '{"iteration":0,"evaluation_count":1,"current_solutions":[[0,0]]}\n'
                '{"iteration":3,"evaluation_count":4,"current_solutions":[[1,0]]}\n')
            history = {"objectives_minimize": [False],
                       "steps": [[0, 1, [0]], [1, 2, [2]], [2, 3, [0]], [3, 4, [1]]]}
            (run / "result.json").write_text(json.dumps({"metadata": {"fitness_history": history}}))
            data = cooccurrence_data(problem, [run])
            self.assertEqual([g["iteration"] for g in data["generations"]], [0, 3])
            self.assertEqual(len(data["nodes"]), 2)
            self.assertEqual(data["fitness_progression"]["runs"][0]["steps"], history["steps"])
            ComputedObjectiveBoundsRunAnalyzer().analyze_run(experiment, run)
            bounds = read_json(run / "analysis/objective_bounds.json")
            self.assertEqual((bounds["lower"], bounds["upper"], bounds["observations"]), ([0], [2], 4))
            self.assertEqual(load_alice_curve(run).current_values, [0, 2, 0, 1])
            CandidateCooccurrenceAnalyzer(data_format="chunked").analyze_experiment(experiment, root)
            output = root / "analysis"
            manifest = read_json(output / "candidate_cooccurrence.json")
            self.assertEqual(manifest["candidate_count"], 2)
            html = (output / manifest["html"]).read_text()
            self.assertIn('data-cooccurrence-manifest="candidate_cooccurrence.json"', html)
            self.assertNotIn("__DATA__", html)
            self.assertEqual(len(set(manifest["assets"])), len(manifest["assets"]))
            payloads = {}
            for name in manifest["assets"]:
                asset = (output / name).read_text()
                # Every asset has one final assignment containing its payload.
                payloads[Path(name).name.rsplit("-", 1)[0]] = json.loads(asset.rsplit("=", 1)[1].strip().rstrip(";"))
            base = payloads["base"]
            self.assertNotIn("encoding", base["nodes"][0])
            self.assertNotIn("encoding_text", base["nodes"][0])
            self.assertEqual(base["generations"][0], {"iteration": 0, "asset": "generation-0"})
            self.assertEqual(payloads["generation-0"], data["generations"][0])
            self.assertEqual(base["generations"][-1], data["generations"][-1])
            self.assertEqual(payloads["all-time"], data["all_time"])
            self.assertEqual(payloads["fitness"], data["fitness_progression"])
            self.assertEqual(payloads["encodings-0"], [[n["id"], n["encoding"]] for n in data["nodes"]])


if __name__ == "__main__":
    unittest.main()
