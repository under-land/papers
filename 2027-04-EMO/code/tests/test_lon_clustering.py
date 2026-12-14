"""Synthetic checks of complete streaming membership and centroid quotients."""
from importlib.util import find_spec
import unittest

import numpy as np
from scipy.spatial.distance import cdist

from src.analyzers.lon_clustering import configuration, cluster_nodes, clustered_graph, centroid_mds


@unittest.skipUnless(find_spec("sklearn"), "optional scikit-learn dependency is not installed")
class ClusteringLONTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.arange(40) * 3 + 10
        self.bits = ((np.arange(40)[:, None] >> np.arange(6)) & 1).astype(np.float32)
        self.scores = np.arange(40, dtype=float) % 9

    def batches(self):
        for offset in range(0, len(self.ids), 9):
            yield self.ids[offset:offset+9], self.bits[offset:offset+9]

    def test_cap_exact_centroids_and_reproducibility(self):
        first, means, meta = cluster_nodes(self.ids, self.batches, max_clusters=5, batch_size=9)
        second, again, _ = cluster_nodes(self.ids, self.batches, max_clusters=5, batch_size=9)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(means, again)
        self.assertLessEqual(len(means), 5)
        self.assertEqual(len(first), len(self.ids))
        for label, centroid in enumerate(means):
            np.testing.assert_array_equal(centroid, self.bits[first == label].mean(axis=0, dtype=float))
        self.assertTrue(np.any((means > 0) & (means < 1)))
        self.assertEqual(meta['original_nodes'], 40)
        self.assertEqual(meta['input'], 'original_binary_encodings')

    def test_quotient_fitness_membership_and_transition_conservation(self):
        edges = np.array([[i, (i+1)%40, 2, 1] for i in range(40)] + [[i, i, 0, 1] for i in range(40)])
        counters = np.zeros((40, 4), dtype=np.int64)
        np.add.at(counters[:, 2:], edges[:, 0], edges[:, 2:])
        for minimize in (True, False):
            graph = clustered_graph(self.ids, self.scores, counters, edges, self.batches,
                                    minimize=minimize, max_clusters=5, batch_size=9)
            self.assertEqual(sum(graph['member_count']), 40)
            self.assertEqual(set(graph['archive_ids']), set(self.ids))
            self.assertTrue(np.all(graph['edges'][:, 0] != graph['edges'][:, 1]))
            self.assertEqual(graph['edges'][:, 2:].sum() + graph['internal_count'].sum(), edges[:, 2:].sum())
            self.assertEqual(graph['excluded_count'].sum(), 0)
            np.testing.assert_array_equal(graph['counters'].sum(axis=0), counters.sum(axis=0))
            for group, (start, stop) in enumerate(zip(graph['member_offsets'], graph['member_offsets'][1:])):
                members = np.searchsorted(self.ids, graph['archive_ids'][start:stop])
                self.assertEqual(graph['score'][group], (min if minimize else max)(self.scores[members]))
                np.testing.assert_array_equal(graph['centroids'][group], self.bits[members].mean(axis=0,dtype=float))

    def test_below_cap_and_empty_centers(self):
        labels, means, meta = cluster_nodes(self.ids, self.batches)
        np.testing.assert_array_equal(labels, np.arange(40))
        np.testing.assert_array_equal(means, self.bits)
        self.assertEqual(meta['training'], 'identity_below_cluster_cap')
        def identical():
            yield self.ids, np.zeros_like(self.bits)
        labels, means, _ = cluster_nodes(self.ids, identical, max_clusters=5)
        self.assertEqual(len(means), 1)
        self.assertTrue(np.all(labels == 0))

    def test_centroid_layout_preserves_fractional_euclidean_geometry(self):
        centroids = np.array([[.1,.1], [.2,.7], [.9,.5], [.7,.3]])
        xy, meta = centroid_mds(centroids)
        np.testing.assert_allclose(cdist(xy,xy), cdist(centroids,centroids)/np.sqrt(2), atol=1e-14)
        self.assertEqual(meta['individual_distance'], 'euclidean_centroid_rms')
        xy, _ = centroid_mds(np.array([[.3,.7]]))
        np.testing.assert_array_equal(xy, [[0,0]])

    def test_invalid_cap_and_incomplete_or_reordered_archives_fail(self):
        for value in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                configuration({'clustering':{'max_clusters':value}})
        def incomplete():
            yield self.ids[:-1], self.bits[:-1]
        def reordered():
            yield self.ids[::-1], self.bits[::-1]
        for batches in (incomplete, reordered):
            with self.assertRaises(ValueError):
                cluster_nodes(self.ids, batches, max_clusters=5)


if __name__ == '__main__':
    unittest.main()
