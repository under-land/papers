import itertools
import unittest

import numpy as np
from satqubolib.formula import CNF
from satqubolib import transformations

from src.problems.sat_solution_encoding import encode_sat_solutions, SUPPORTED_TRANSFORMATIONS
from src.analyzers.candidate_cooccurrence import candidate_mds
from src.analyzers.candidate_projection import binary_mds_extension, project_binary_mds
from src.problems import BinaryOneMaxProblem


class SATSolutionEncodingTests(unittest.TestCase):
    def test_each_clause_sign_pattern_maps_every_sat_model_to_global_minimum(self):
        for signs in itertools.product((-1, 1), repeat=3):
            clause = [sign * index for index, sign in enumerate(signs, 1)]
            # Deliberately unsorted literals exercise upstream CNF normalization.
            clauses = [clause[::-1]]
            models = [tuple(index if bit else -index for index, bit in enumerate(bits, 1))
                      for bits in itertools.product((False, True), repeat=3)
                      if any(bit == (literal > 0) for bit, literal in zip(bits, clause))]
            for name in SUPPORTED_TRANSFORMATIONS:
                with self.subTest(signs=signs, transformation=name):
                    vectors, details = encode_sat_solutions(clauses, models, name)
                    conversion = getattr(transformations, name)(CNF(clauses))
                    conversion.create_qubo()
                    labels = details['variable_labels']
                    def energy(vector):
                        return sum(value * vector[labels.index(a)] * vector[labels.index(b)]
                                   for (a, b), value in conversion.qubo.items())
                    minimum = min(energy(vector) for vector in itertools.product((0, 1), repeat=len(labels)))
                    self.assertEqual(details['energies'], [minimum] * 7)
                    self.assertTrue(all(energy(vector.astype(int)) == minimum for vector in vectors))
                    again, _ = encode_sat_solutions(clauses, models, name)
                    np.testing.assert_array_equal(vectors, again)
                    if name != 'ChoiSAT':
                        np.testing.assert_array_equal(vectors[:, :3], np.asarray(models) > 0)
                    else:
                        np.testing.assert_array_equal(vectors.sum(axis=1), np.ones(7))

    def test_shared_variables_and_invalid_models(self):
        clauses = [[-3, 2, 1], [1, -2, 3], [-1, 2, -3]]
        models = [tuple(i if bit else -i for i, bit in enumerate(bits, 1))
                  for bits in itertools.product((False, True), repeat=3)
                  if all(any(bits[abs(lit) - 1] == (lit > 0) for lit in clause) for clause in clauses)]
        for name in SUPPORTED_TRANSFORMATIONS:
            vectors, details = encode_sat_solutions(clauses, models, name)
            self.assertEqual(len(vectors), len(models))
            self.assertEqual(len(set(details['energies'])), 1)
        with self.assertRaises(ValueError):
            encode_sat_solutions([[1, 2, 3]], [[-1, -2, -3]], 'ChoiSAT')

    def test_saved_mds_extension_preserves_existing_axes_and_new_points(self):
        rng = np.random.default_rng(17)
        encodings = rng.integers(0, 2, size=(80, 12))
        problem = BinaryOneMaxProblem(dimension=12)
        for limit in (16, None):
            coordinates, layout = candidate_mds(encodings, problem, max_landmarks=limit)
            ids = layout['landmark_candidate_ids']
            landmarks = encodings[ids]
            extension = binary_mds_extension(landmarks, coordinates[ids])
            np.testing.assert_allclose(project_binary_mds(encodings, landmarks, extension), coordinates, atol=1e-10)
            # A saved rotation/reflection must also remain exactly that rotation.
            rotated = coordinates @ np.asarray([[0., -1.], [-1., 0.]])
            extension = binary_mds_extension(landmarks, rotated[ids])
            np.testing.assert_allclose(project_binary_mds(encodings, landmarks, extension), rotated, atol=1e-10)
        repeated = np.zeros((3, 4))
        extension = binary_mds_extension(repeated, np.zeros((3, 2)))
        np.testing.assert_array_equal(project_binary_mds(np.ones((2, 4)), repeated, extension), np.zeros((2, 2)))


if __name__ == '__main__':
    unittest.main()
