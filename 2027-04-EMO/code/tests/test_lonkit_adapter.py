"""Synthetic checks against native lonkit graphs and metric definitions."""
import unittest
from importlib.util import find_spec

import numpy as np

from src.analyzers.lon_aggregation import neutral_components
from src.analyzers.lonkit_adapter import make_lon, metrics_for_graph, settings, variants


@unittest.skipUnless(find_spec('lonkit'), 'optional lonkit dependency is not installed')
class LonkitAdapterTests(unittest.TestCase):
    def build(self, scores, edges, minimize=True):
        scores = np.asarray(scores)
        edges = np.asarray(edges, dtype=np.int64).reshape(-1, 4)
        counters = np.zeros((len(scores), 4), dtype=np.int64)
        np.add.at(counters[:, 2:], edges[:, 0], edges[:, 2:])
        return list(variants(np.arange(len(scores)), scores, counters, edges, minimize=minimize))

    def test_native_metrics_weights_isolates_and_membership_for_both_directions(self):
        edges = [[0, 1, 2, 1], [1, 2, 1, 0], [2, 0, 1, 0], [3, 3, 0, 1]]
        for minimize, scores in ((True, [2., 2., 1., 3.]), (False, [-2., -2., -1., -3.])):
            lon, clon, cmlon = self.build(scores, edges, minimize)
            source = make_lon(scores, edges, minimize=minimize)
            self.assertEqual(lon['landscape_metrics']['values']['global_strength'], .2)
            self.assertEqual(clon['member_count'].tolist(), [2, 1, 1])
            self.assertEqual(cmlon['member_count'].tolist(), [2, 1, 1])
            self.assertEqual(cmlon['edges'].tolist(), [[0, 1, 1, 0]])
            self.assertEqual(cmlon['landscape_metrics']['values']['neutral'], .25)
            self.assertEqual(cmlon['landscape_metrics']['values']['global_funnel_proportion'], 2/3)
            with self.assertWarns(UserWarning):
                expected = source.to_cmlon().compute_network_metrics()
            actual = cmlon['landscape_metrics']['values']
            self.assertEqual({key:actual[key] for key in expected}, expected)
            self.assertIsNone(actual['success'])
            self.assertEqual(sum(cmlon['internal_count']) + sum(cmlon['excluded_count'])
                             + cmlon['edges'][:, 2:].sum(), np.asarray(edges)[:, 2:].sum())

    def test_default_iterative_compression_can_merge_more_than_one_pass(self):
        scores = [0., .9e-12, 1.8e-12, -.5e-12]
        edges = np.array([[0, 1, 1, 0], [1, 2, 1, 0], [2, 3, 1, 0]])
        self.assertEqual(len(set(neutral_components(scores, edges, epsilon=1e-12))), 2)
        _, clon, cmlon = self.build(scores, edges)
        self.assertEqual(clon['member_count'].tolist(), [4])
        self.assertEqual(cmlon['member_count'].tolist(), [4])

    def test_loops_and_no_external_edges_preserve_every_optimum(self):
        for edges in ([], [[0, 0, 2, 1], [1, 1, 4, 0]]):
            for graph in self.build([0., 0.], edges):
                self.assertEqual(len(graph['score']), 2)
                self.assertEqual(graph['edges'].shape, (0, 4))
                self.assertEqual(graph['landscape_metrics']['values']['n_funnels'], 2)

    def test_existing_graph_metrics_never_recompress_and_use_default_tolerance(self):
        graph = dict(kind='cmlon', score=[0., .5], edges=[[1, 0, 3, 0]], epsilon=100.)
        source = make_lon([0., .5, 1., 2.], [], minimize=True)
        result = metrics_for_graph(graph, minimize=True, source_lon=source)
        self.assertEqual(result['values']['n_optima'], 2)
        self.assertEqual(result['values']['neutral'], .5)
        self.assertEqual(result['eq_atol'], 1e-12)
        self.assertEqual(graph['epsilon'], 100.)
        self.assertEqual(settings(False)['configuration'], dict(fitness_aggregation='min',
            warn_on_duplicates=True, max_fitness_deviation=None, eq_atol=1e-12, minimize=False))


if __name__ == '__main__':
    unittest.main()
