from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.experiment import OptimizationExperiment, RunContext
from src.problems import QUBOFromDataset, QUBOFromSATQUBOLIB
from src.problems.qubo_dataset import read_dimacs_3sat, SATQUBOLIB_TRANSFORMATIONS
from src.problems.registry import available_problems
from src.solvers import PymooGAOptimizer, PySwarmsBinaryPSOOptimizer


def write_cnf(path, count=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'c synthetic test formula\np cnf 3 {count}\n' +
                    ''.join('1 2 3 0\n' if i % 2 else '1 -2 -3 0\n' for i in range(count)))


class QUBODatasetTests(unittest.TestCase):
    def test_registry_does_not_require_external_datasets(self):
        with patch('src.problems.registry.PROBLEM_CLASSES', ()), \
             patch('src.problems.registry.discover_ioh_problem_names', return_value=[]):
            listed = {problem.name: problem for problem in available_problems()}
        for name in ('qubo_from_dataset', 'qubo_from_satqubolib'):
            self.assertEqual(listed[name].dimension, 0)
            self.assertTrue(listed[name].minimize)

    def test_permutation_is_without_replacement_and_reload_safe(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for i in range(5):
                np.savetxt(root / f'{i}.txt', np.eye(3) * (i + 1))
            problem = QUBOFromDataset(directory=root, seed=17)
            batch = problem.sample_instances(5)
            expected = [f'{i}.txt' for i in np.random.default_rng(17).permutation(5)]
            self.assertEqual([p.source_file.name for p in batch], expected)
            self.assertEqual(len({p.source_file for p in batch}), 5)
            self.assertEqual(problem.to_json(), QUBOFromDataset(directory=root, seed=17).to_json())
            self.assertEqual(problem.to_json(), batch[0].to_json())
            self.assertEqual([p.to_json() for p in batch],
                             [p.to_json() for p in problem.sample_instances(5)])
            self.assertEqual(QUBOFromDataset(directory=root, seed=17, instance_index=3).to_json(), batch[3].to_json())
            with self.assertRaisesRegex(ValueError, 'exhausted'):
                problem.sample_instances(6)
            with self.assertRaisesRegex(ValueError, 'exhausted'):
                QUBOFromDataset(directory=root, instance_index=5)
            for count in (0, -1, True, 1.5):
                with self.assertRaises(ValueError):
                    problem.sample_instances(count)

    def test_raw_energy_linear_terms_symmetric_entries_and_serialization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            matrix = np.array([[-2, 3, 0], [3, 1, -4], [0, 0, 5.]])
            np.savetxt(root / 'matrix.txt', matrix)
            problem = QUBOFromDataset(directory=root, dimension=3)
            self.assertEqual(problem.evaluate([1, 1, 1]), 6)
            self.assertEqual(problem.evaluate([1, 0, 0]), -2)
            self.assertEqual(problem.evaluate([0, 0, 0]), 0)
            self.assertTrue(problem.minimize)
            self.assertEqual((problem.lower_bound, problem.upper_bound), (0, 1))
            self.assertIsNone(problem.best_result())
            saved = json.loads(json.dumps(problem.to_json()))
            self.assertEqual(saved['source_sha256'], hashlib.sha256((root / 'matrix.txt').read_bytes()).hexdigest())
            np.testing.assert_array_equal(saved['qubo_matrix'], matrix)
            self.assertEqual(saved['variable_labels'], [0, 1, 2])
            with self.assertRaises(ValueError):
                problem.qubo_matrix[0, 0] = 1
            for candidate in ([1, 0], [1, .5, 0], [1, np.nan, 0], [[1, 0, 0]], [2, 0, 0]):
                with self.assertRaises(ValueError):
                    problem.evaluate(candidate)
            with self.assertRaisesRegex(ValueError, 'Expected a 4'):
                QUBOFromDataset(directory=root, dimension=4)

    def test_validation_and_fixed_size_batches(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, 'no files'):
                QUBOFromDataset(directory=root)
            np.savetxt(root / 'a.txt', np.eye(2))
            np.savetxt(root / 'b.txt', np.eye(3))
            for options in ({'seed': -1}, {'seed': True}, {'instance_index': 1.5},
                            {'dimension': 0}, {'encoding': 'unknown'}, {'pattern': '../*'}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    QUBOFromDataset(directory=root, **options)
            with self.assertRaises(ValueError):
                QUBOFromDataset(directory=root).sample_instances(2)
            (root / 'bad.txt').write_text('1 nan\n2 3\n')
            with self.assertRaisesRegex(ValueError, 'finite square'):
                QUBOFromDataset(directory=root, pattern='bad.txt')
            (root / 'bad.txt').write_text('1 2 3\n4 5 6\n')
            with self.assertRaisesRegex(ValueError, 'finite square'):
                QUBOFromDataset(directory=root, pattern='bad.txt')
        with self.assertRaises(ValueError):
            QUBOFromDataset()
        with self.assertRaises(FileNotFoundError):
            QUBOFromDataset(directory=root / 'missing')

    def test_multiple_optimizer_runs_keep_one_matrix(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.savetxt(root / 'matrix.txt', np.triu(np.ones((5, 5))))
            problem = QUBOFromDataset(directory=root)
            initial = problem.to_json()
            for optimizer in (PymooGAOptimizer(population_size=6, eliminate_duplicates=False),
                              PySwarmsBinaryPSOOptimizer(population_size=6)):
                experiment = OptimizationExperiment(target_runs=2, problem=problem,
                                                    optimizer=optimizer, max_iterations=2)
                for run_index in range(2):
                    context = RunContext(run_id='test', run_index=run_index, seed=run_index,
                                         run_dir=root, rng=np.random.default_rng(run_index))
                    result = experiment.run(context)
                    for sample in result.metadata['samples']:
                        self.assertEqual(sample['objectives'], [problem.evaluate(sample['solution'])])
                    self.assertEqual(initial, problem.to_json())

    def test_dimacs_whitespace_wrapped_clauses_and_validation(self):
        clauses, variables = read_dimacs_3sat(' c comment\n p cnf 4 2\n1 -2\n3 0 2 3 -4 0\n')
        self.assertEqual((clauses, variables), ([[1, -2, 3], [2, 3, -4]], 4))
        for text in ('1 2 3 0', 'p cnf 3 2\n1 2 3 0', 'p cnf 3 1\n1 2 3',
                     'p cnf 3 1\n1 2 4 0', 'p cnf 3 1\n1 -1 3 0',
                     'p cnf 3 1\n1 2 0', 'p cnf 3 1\nx 2 3 0',
                     'p cnf 0 1\n', 'p cnf 3 1\np cnf 3 1\n1 2 3 0'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_dimacs_3sat(text)

    def test_satqubolib_configuration_and_missing_dependency(self):
        for options in ({'flag': 'other'}, {'size': 700}, {'size': True}, {'size': 800.0}):
            with self.assertRaises(ValueError):
                QUBOFromSATQUBOLIB(**options)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(FileNotFoundError, 'pip package excludes'):
                QUBOFromSATQUBOLIB(repository=root)
            write_cnf(root / '0.cnf')
            with patch.dict('sys.modules', {'satqubolib': None, 'satqubolib.formula': None}):
                with self.assertRaisesRegex(ImportError, 'requirements.txt'):
                    QUBOFromDataset(directory=root, encoding='satqubolib_cnf')
            with self.assertRaisesRegex(ValueError, 'transformation'):
                QUBOFromDataset(directory=root, encoding='satqubolib_cnf', transformation='unknown')

    def test_all_transformations_match_upstream_sparse_energy(self):
        from satqubolib.formula import CNF
        from satqubolib import transformations
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_cnf(root / '0.cnf', count=2)
            clauses, _ = read_dimacs_3sat((root / '0.cnf').read_text())
            for transformation in SATQUBOLIB_TRANSFORMATIONS:
                with self.subTest(transformation=transformation):
                    problem = QUBOFromDataset(directory=root, encoding='satqubolib_cnf',
                                              transformation=transformation)
                    upstream = getattr(transformations, transformation)(CNF(clauses))
                    upstream.create_qubo()
                    for _ in range(5):
                        vector = problem.sample_solution(np.random.default_rng(_))
                        mapping = dict(zip(problem.variable_labels, vector))
                        energy = sum(weight * mapping[a] * mapping[b] for (a, b), weight in upstream.qubo.items())
                        self.assertEqual(problem.evaluate(vector), energy)

    def test_satqubolib_layout_sizes_batch_and_serialization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for flag in ('balanced', 'no_triangle'):
                for size in (800, 900, 1000):
                    directory = root / 'dataset' / flag / str(size)
                    for index in range(2):
                        write_cnf(directory / f'{index}.cnf', count=size)
                    problem = QUBOFromSATQUBOLIB(repository=root, flag=flag, size=size, seed=2)
                    self.assertEqual(problem.dimension, size + 3)
                    self.assertEqual(problem.transformation, 'NuessleinNMSAT')
                    self.assertEqual(problem.source_file.parent, directory.resolve())
                    batch = problem.sample_instances(2)
                    self.assertNotEqual(batch[0].source_file, batch[1].source_file)
                    self.assertTrue(all(isinstance(p, QUBOFromSATQUBOLIB) for p in batch))
                    saved = json.loads(json.dumps(problem.to_json()))
                    self.assertEqual((saved['flag'], saved['size'], saved['transformation']),
                                     (flag, size, 'NuessleinNMSAT'))
            write_cnf(root / 'dataset/balanced/800/0.cnf', count=2)
            (root / 'dataset/balanced/800/1.cnf').unlink()
            with self.assertRaisesRegex(ValueError, 'clause count'):
                QUBOFromSATQUBOLIB(repository=root)


if __name__ == '__main__':
    unittest.main()
