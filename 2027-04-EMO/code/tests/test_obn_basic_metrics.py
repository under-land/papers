import unittest
from src.analyzers.obn_basic_metrics import basic_graph_metrics


class BasicMetricsTests(unittest.TestCase):
    def graph(self, names, pairs):
        return basic_graph_metrics([{'id': n} for n in names], [{'source': a, 'target': b} for a, b in pairs])

    def test_undirected_chain_and_isolate(self):
        m = self.graph('abcd', [('a', 'b'), ('b', 'c')])
        self.assertEqual(m['n_components'], 2)
        self.assertEqual(m['reachable_pairs'], 3)
        self.assertAlmostEqual(m['average_path_length'], 4/3)
        self.assertEqual(m['maximum_path_length'], 2)
        self.assertAlmostEqual(m['mean_betweenness_centrality'], 1/12)

    def test_directed_cycle_loops_and_parallel_edges(self):
        m = self.graph('abc', [('a', 'b'), ('b', 'c'), ('c', 'a'), ('a', 'a'), ('a', 'b')])
        self.assertEqual(m['n_components'], 1)
        self.assertEqual(m['reachable_pairs'], 3)
        self.assertEqual(m['average_path_length'], 1)
        self.assertEqual(m['maximum_path_length'], 1)
        self.assertEqual(m['mean_betweenness_centrality'], 0)
        self.assertAlmostEqual(self.graph('abcd', [('a','b'),('a','c'),('a','d')])['mean_betweenness_centrality'], .25)

    def test_empty_singleton_and_no_reachable_pairs(self):
        self.assertEqual(self.graph([], [])['n_components'], 0)
        for names in ('a', 'ab'):
            m = self.graph(names, [])
            self.assertIsNone(m['average_path_length'])
            self.assertIsNone(m['maximum_path_length'])
            self.assertEqual(m['mean_betweenness_centrality'], 0)
            self.assertEqual(m['n_components'], len(names))

    def test_unknown_endpoints_fail(self):
        with self.assertRaisesRegex(ValueError, 'unknown node'):
            self.graph('a', [('a', 'b')])


if __name__ == '__main__':
    unittest.main()
