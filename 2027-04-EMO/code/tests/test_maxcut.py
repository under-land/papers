"""Independent synthetic graphs verify direct, translated and archived MaxCut."""
import hashlib
import itertools
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.experiment import OptimizationExperiment, RunContext
from src.instance_archive import InstanceArchive
from src.problems import (MaxCutBatch, MaxCutDataset, MaxCutFromDataset, MaxCutInstance,
                          MaxCutProblem, QUBOFromMaxCut, convert_maxcut_to_qubo)
from src.solvers import PymooGAOptimizer
from src.study import Study


def collection(root):
    """Author small fixtures independently; no external benchmark data is used."""
    root.mkdir()
    records = []
    for name, data, bits, status, cut in (
            ("c", b"4 3\n1 2 1\n2 3 -2\n1 3 0.5\n", "0110", "verified_feasible", "1.5"),
            ("a", b"3 2\n1 2 2\n2 3 3\n", "010", "certified_optimal_parity", "5"),
            ("b", b"2 1\n1 2 -4\n", "00", "verified_feasible", "0")):
        (root / (name + ".mc")).write_bytes(data)
        (root / (name + ".txt")).write_text(bits + "\n")
        n, m = map(int, data.splitlines()[0].split())
        records.append(dict(id=name, file=name+".mc", sha256=hashlib.sha256(data).hexdigest(),
                            n=n, m=m, solution_file=name+".txt", reference_cut=cut,
                            reference_status=status, family="synthetic"))
    (root / "manifest.json").write_text(json.dumps(records))
    (root / "subsets").mkdir()
    (root / "subsets/pair.txt").write_text("c.mc\na.mc\n")
    return root


class MaxCutTests(unittest.TestCase):
    def test_signed_graph_formulations_match_every_cut_and_ising_energy(self):
        graph = MaxCutInstance(b"5 4\n1 2 2\n3 1 -1.5\n2 3 0.25\n3 4 0\n")
        direct = MaxCutProblem(instance=graph)
        models = [QUBOFromMaxCut(instance=graph, transformation=name) for name in ("MQLib", "DIMOD")]
        edges = [(0, 1, 2), (0, 2, -1.5), (1, 2, 0.25), (2, 3, 0)]
        maximum, minima = -np.inf, [np.inf, np.inf]
        for bits in itertools.product((0, 1), repeat=5):
            cut = sum(w for u, v, w in edges if bits[u] != bits[v])
            spin_energy = sum(w * (2*bits[u]-1) * (2*bits[v]-1) for u, v, w in edges)
            self.assertEqual(direct.evaluate(bits), cut)
            energies = [model.evaluate(bits) for model in models]
            self.assertEqual(energies, [-cut, spin_energy])
            for index, model in enumerate(models):
                self.assertEqual(model.cut_value_from_energy(energies[index]), cut)
                self.assertEqual(model.dimension, 5)
                self.assertFalse(model.qubo_matrix.flags.writeable)
                self.assertTrue(model.minimize)
                minima[index] = min(minima[index], energies[index])
            maximum = max(maximum, cut)
        self.assertEqual(minima, [-maximum, sum(w for _, _, w in edges)-2*maximum])
        self.assertFalse(direct.minimize)
        self.assertEqual(direct.variable_labels, [1, 2, 3, 4, 5])
        self.assertEqual(direct.variable_type, "binary")
        np.testing.assert_array_equal(models[0].qubo_matrix[4], np.zeros(5))
        self.assertIsNone(direct.best_result())

    def test_empty_graph_and_invalid_input_are_handled(self):
        empty = MaxCutInstance(b"3 0\n")
        for name in ("mqlib", "dimod"):
            model = QUBOFromMaxCut(instance=empty, transformation=name)
            self.assertEqual(model.evaluate([0, 1, 0]), 0)
        for data in (b"", b"0 0", b"3 2\n1 2 1\n", b"3 1\n1 1 1\n",
                     b"3 1\n0 2 1\n", b"3 1\n1 4 1\n", b"3 1\n1 2 nan\n",
                     b"3 2\n1 2 1\n2 1 2\n", b"3 1\n1 2 1 2\n"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                MaxCutInstance(data)
        for solution in ([0, 1], [0, 1, 0.5], [[0, 1, 0]], [0, np.nan, 1]):
            with self.subTest(solution=solution), self.assertRaises(ValueError):
                MaxCutProblem(instance=empty).evaluate(solution)
        with self.assertRaises(ValueError):
            convert_maxcut_to_qubo(empty, "unknown")
        with self.assertRaises(ValueError):
            MaxCutProblem(instance=empty, dimension=True)

    def test_dataset_selection_is_fixed_without_replacement_and_rng_isolated(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = collection(Path(temporary)/"dataset")
            state = np.random.get_state()
            sampled = [MaxCutFromDataset(directory=root, seed=19, instance_index=i) for i in range(3)]
            self.assertEqual(len({p.instance.sha256 for p in sampled}), 3)
            self.assertEqual(MaxCutFromDataset(directory=root, seed=19).instance.sha256, sampled[0].instance.sha256)
            self.assertEqual([p.instance.sha256 for p in sampled[0].sample_instances(3)],
                             [p.instance.sha256 for p in sampled])
            for a, b in zip(state, np.random.get_state()):
                np.testing.assert_equal(a, b)
            subset = MaxCutDataset(root, "pair")
            self.assertEqual({row["id"] for row in subset.records}, {"a", "c"})
            with self.assertRaisesRegex(ValueError, "exhausted"):
                subset.sample(0, 2)
            with self.assertRaisesRegex(ValueError, "exhausted"):
                sampled[0].sample_instances(4)
            self.assertNotIn(str(root), json.dumps(sampled[0].to_json()))

    def test_preparation_extends_reuses_and_execution_needs_no_source_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = collection(root/"dataset")
            archive = InstanceArchive.for_study(root/"study")
            first = MaxCutBatch(dataset, count=1, seed=13)
            Study(instance_generators=[first]).prepare_instances(archive)
            key = first.instance_key(0)
            created = archive.describe(key)["created_at"]
            batch = MaxCutBatch(dataset, count=3, seed=13)
            report = batch.prepare(archive)
            self.assertEqual(len(report["instances"]), 3)
            self.assertEqual(archive.describe(key)["created_at"], created)
            self.assertEqual(batch.prepare(archive), report)
            dataset.rename(root/"unavailable")
            with patch("src.problems.maxcut.convert_maxcut_to_qubo", side_effect=AssertionError("must load prepared Q")), \
                 patch.object(MaxCutDataset, "sample", side_effect=AssertionError("must use archive")):
                for index in range(3):
                    direct = MaxCutProblem(archive=archive, instance_key=batch.instance_key(index))
                    bits = direct.sample_solution(np.random.default_rng(41))
                    for name in ("mqlib", "dimod"):
                        qubo = QUBOFromMaxCut(archive=archive, instance_key=batch.instance_key(index), transformation=name)
                        self.assertAlmostEqual(qubo.cut_value_from_energy(qubo.evaluate(bits)), direct.evaluate(bits))
                        restored = pickle.loads(pickle.dumps(qubo))
                        self.assertEqual(restored.evaluate(bits), qubo.evaluate(bits))
                        self.assertNotIn("qubo_matrix", qubo.to_json())
                        self.assertNotIn("graph", direct.to_json())

    def test_references_are_not_mistaken_for_optima(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = collection(Path(temporary)/"dataset")
            dataset = MaxCutDataset(root)
            for row in dataset.records:
                direct = MaxCutProblem(instance=dataset.load(row))
                if row["id"] == "a":
                    self.assertEqual(direct.best_result(), 5)
                    self.assertEqual(direct.evaluate(direct.best_solution()), 5)
                    for name in ("mqlib", "dimod"):
                        qubo = QUBOFromMaxCut(instance=direct.instance, transformation=name)
                        self.assertEqual(qubo.evaluate(qubo.best_solution()), qubo.best_result())
                else:
                    self.assertIsNone(direct.best_result())
                    self.assertIsNone(direct.best_solution())
            with self.assertRaisesRegex(ValueError, "reported cut"):
                MaxCutInstance(b"2 1\n1 2 1\n", {"reference_cut":2}, (0, 1))
            with self.assertRaisesRegex(ValueError, "parity"):
                MaxCutInstance(b"3 3\n1 2 1\n2 3 1\n1 3 1\n",
                               {"reference_status":"certified_optimal_parity"}, (0, 1, 0))

    def test_corruption_paths_and_conflicting_preparation_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = collection(root/"dataset")
            archive = InstanceArchive.for_study(root/"study")
            batch = MaxCutBatch(dataset, count=1)
            batch.prepare(archive)
            with self.assertRaisesRegex(ValueError, "policy differs"):
                MaxCutBatch(dataset, count=1, transformations=("mqlib",)).prepare(archive)
            (dataset/"a.mc").write_bytes(b"3 0\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                MaxCutDataset(dataset).load(MaxCutDataset(dataset).records[0])
            records = json.loads((dataset/"manifest.json").read_text())
            records[0]["file"] = "../outside.mc"
            (dataset/"manifest.json").write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, "relative paths"):
                MaxCutDataset(dataset)
            for params in ({"count":True}, {"count":-1}, {"count":1, "seed":False}):
                with self.assertRaises(ValueError):
                    MaxCutBatch(dataset, **params)
            key = batch.instance_key(0)
            matrix_file = root/"study/instances"/key/"dimod.npy"
            matrix_file.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                QUBOFromMaxCut(archive=archive, instance_key=key, transformation="dimod")

    def test_binary_ga_can_solve_direct_and_translated_problems(self):
        graph = MaxCutInstance(b"4 4\n1 2 1\n2 3 1\n3 4 1\n4 1 1\n")
        problems = [MaxCutProblem(instance=graph), *[QUBOFromMaxCut(instance=graph, transformation=name)
                                                    for name in ("mqlib", "dimod")]]
        with tempfile.TemporaryDirectory() as temporary:
            for problem in problems:
                optimizer = PymooGAOptimizer(population_size=4, eliminate_duplicates=False)
                experiment = OptimizationExperiment(target_runs=1, problem=problem, optimizer=optimizer, max_iterations=3)
                context = RunContext("fixture", 0, 7, Path(temporary), np.random.default_rng(7))
                result = experiment.run(context)
                self.assertEqual(len(result.steps), 3)
                self.assertTrue(all(len(x)==4 and set(x)<={0, 1}
                                    for step in result.steps for x in step.current_solutions))


if __name__ == "__main__":
    unittest.main()
