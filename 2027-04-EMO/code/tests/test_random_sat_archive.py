import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.instance_archive import InstanceArchive
from src.problems import QUBOFromInstanceArchive
from src.problems.qubo_dataset import convert_3sat_to_qubo, read_dimacs_3sat
from src.problems.random_sat import Random3SATBatch, generate_random_3sat
from src.runner import ExperimentRunner, load_study
from src.solvers import PymooGAOptimizer, PySwarmsBinaryPSOOptimizer




class RandomSATArchiveTests(unittest.TestCase):
    def test_generator_is_deterministic_valid_and_does_not_change_caller_rng(self):
        state = np.random.get_state()
        first = generate_random_3sat(20, 84, 123)
        after = np.random.get_state()
        self.assertEqual(state[0], after[0])
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])
        self.assertEqual(first, generate_random_3sat(20, 84, 123))
        self.assertNotEqual(first, generate_random_3sat(20, 84, 124))
        clauses, variables = read_dimacs_3sat(first.decode())
        self.assertEqual((variables, len(clauses)), (20, 84))
        self.assertTrue(all(len({abs(value) for value in clause}) == 3 for clause in clauses))
        for args in ((2, 10, 1), (3, 0, 1), (True, 10, 1), (3, 1, -1), (3, 1, 2**32)):
            with self.assertRaises(ValueError):
                generate_random_3sat(*args)

    def test_translations_preserve_unused_variables_and_satisfying_minima(self):
        clauses = [[1, -3, 5], [-1, 3, 5]]
        for transformation in ("NuessleinNMSAT", "ChancellorSAT"):
            matrix, labels = convert_3sat_to_qubo(clauses, transformation, declared_variables=6)
            self.assertEqual(matrix.shape, (8, 8))
            self.assertEqual(labels, list(range(1, 9)))
            self.assertFalse(matrix[1].any())
            self.assertFalse(matrix[:, 1].any())
            self.assertFalse(matrix[5].any())
            minima = []
            for bits in itertools.product((0, 1), repeat=6):
                best = min(float(np.asarray((*bits, *aux)) @ matrix @ np.asarray((*bits, *aux)))
                           for aux in itertools.product((0, 1), repeat=2))
                satisfied = all(any(bool(bits[abs(lit) - 1]) == (lit > 0) for lit in clause) for clause in clauses)
                minima.append((best, satisfied))
            optimum = min(value for value, _ in minima)
            self.assertTrue(all((value == optimum) == satisfied for value, satisfied in minima))

    def test_archive_reuse_never_regenerates_and_problem_never_reads_files_directly(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = InstanceArchive.for_study(temporary)
            batch = Random3SATBatch(12, 50, (41, 42))
            summary = batch.prepare(archive)
            manifests = [archive.describe(batch.instance_key(index)) for index in range(2)]
            with patch("src.problems.random_sat.generate_random_3sat", side_effect=AssertionError("must reuse")):
                self.assertEqual(batch.prepare(archive), summary)
            self.assertEqual(manifests, [archive.describe(batch.instance_key(index)) for index in range(2)])
            for transformation in batch.transformations:
                key = batch.instance_key(0)
                problem = QUBOFromInstanceArchive(archive=archive, instance_key=key,
                                                matrix_payload=transformation + ".npy")
                self.assertEqual(problem.dimension, 62)
                clauses, _ = read_dimacs_3sat(archive.get_bytes(key, "formula.cnf").decode())
                expected, _ = convert_3sat_to_qubo(clauses, transformation, declared_variables=12)
                np.testing.assert_array_equal(problem.qubo_matrix, expected)
                self.assertEqual(problem.metadata["source_sha256"], manifests[0]["metadata"]["source_sha256"])
                self.assertNotIn(temporary, json.dumps(problem.to_json()))
                self.assertEqual(problem.evaluate(np.zeros(62, dtype=int)), 0)
                with self.assertRaises(ValueError):
                    problem.qubo_matrix[0, 0] = 1
            self.assertFalse(list(Path(temporary).rglob("run-*")))

