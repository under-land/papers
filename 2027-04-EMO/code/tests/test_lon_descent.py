import itertools
import random
import unittest

import numpy as np

from src.analyzers.lon_descent import MaxCutDescent, onemax_descent


class LONDescentTests(unittest.TestCase):
    def test_cut_matches_exhaustive_best_improvement_with_signed_weights_and_isolate(self):
        endpoints = np.array([[0, 1], [0, 2], [1, 2], [2, 3]])
        weights = np.array([1.5, -2, 3, -.25])
        solver = MaxCutDescent(5, endpoints, weights)

        def score(bits):
            return float(sum(w for (u, v), w in zip(endpoints, weights) if bits[u] != bits[v]))

        def reference(start, rng):
            bits = list(start)
            while True:
                gains = [score(bits[:i] + [1 - bits[i]] + bits[i+1:]) - score(bits) for i in range(5)]
                best = max(gains)
                if best <= 1e-10:
                    return bits, score(bits)
                index = rng.choice([i for i, gain in enumerate(gains) if abs(gain - best) < 1e-10])
                bits[index] = 1 - bits[index]

        for start in itertools.product((0, 1), repeat=5):
            actual = solver(start, random.Random(17))
            self.assertEqual(actual, reference(start, random.Random(17)))
            self.assertEqual(actual[0][4], start[4])

    def test_edgeless_graph_and_onemax(self):
        self.assertEqual(MaxCutDescent(3, [], [])([0, 1, 0], random.Random(2)), ([0, 1, 0], 0))
        self.assertEqual(onemax_descent([0, 1, 0], random.Random(2)), ([1, 1, 1], 3))


if __name__ == '__main__':
    unittest.main()
