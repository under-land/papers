import unittest
import numpy as np
from src.analyzers.lon_aggregation import abstraction_labels, quotient, markov_communities, neutral_components, lon_view_types


class LONAggregationTests(unittest.TestCase):
    def test_selectable_epsilon_variants_have_stable_ids_and_baseline_types(self):
        views = lon_view_types([10, 0, 1, 5])
        self.assertEqual(len(views), 10)
        self.assertEqual(len({view['id'] for view in views}), 10)
        for kind in ('clon', 'cmlon'):
            group = [view for view in views if view['kind'] == kind]
            self.assertEqual([view['epsilon'] for view in group], [0, 1, 5, 10])
            self.assertEqual(group[0]['id'], kind)
        self.assertEqual([view['id'] for view in lon_view_types()], ['basic','clon','cmlon','community'])
        self.assertEqual(views[-1]['epsilon'], 0)
        # Close numeric values must not collide through display rounding.
        self.assertEqual(len({v['id'] for v in lon_view_types([0, .10000001, .10000002])}), 8)
        for invalid in ([], [0, 0], [-1, 0], [np.inf]):
            with self.assertRaises(ValueError): lon_view_types(invalid)

    def setUp(self):
        # 0--1 is neutral; 2 has the same score but no neutral connection.
        self.scores = np.array([5., 5., 5., 3., 8.])
        self.edges = np.array([[0, 1, 2, 1], [1, 0, 1, 0], [1, 3, 2, 2],
                               [3, 0, 0, 3], [4, 3, 1, 1]], dtype=np.int64)
        self.ids = np.arange(10, 15)
        self.counters = np.zeros((5, 4), dtype=np.int64)
        self.counters[:, 0] = [3, 6, 1, 5, 4]
        self.counters[:, 1] = 1
        np.add.at(self.counters[:, 2:], self.edges[:, 0], self.edges[:, 2:])

    def test_neutral_components_require_connectivity_and_keep_isolates(self):
        labels, metadata = abstraction_labels(self.scores, self.edges)
        np.testing.assert_array_equal(labels['clon'], [0, 0, 1, 2, 3])
        np.testing.assert_array_equal(labels['clon'], labels['cmlon'])
        self.assertEqual(metadata['algorithm'], 'sparse_mcl')
        again, other = abstraction_labels(self.scores, self.edges[::-1])
        np.testing.assert_array_equal(labels['community'], again['community'])

    def test_quotient_preserves_counts_membership_and_all_source_denominators(self):
        labels, _ = abstraction_labels(self.scores, self.edges)
        graph = quotient(self.ids, self.scores, self.counters, self.edges, labels['clon'], kind='clon')
        np.testing.assert_array_equal(graph['member_count'], [2, 1, 1, 1])
        np.testing.assert_array_equal(graph['archive_ids'], self.ids)
        np.testing.assert_array_equal(graph['member_offsets'], [0, 2, 3, 4, 5])
        self.assertEqual(int(graph['edges'][:, 2:].sum()), int(self.edges[:, 2:].sum()))
        np.testing.assert_array_equal(graph['counters'].sum(axis=0), self.counters.sum(axis=0))
        self.assertEqual(graph['internal_count'][0], 4)
        self.assertEqual(graph['representative_id'][0], 10)
        self.assertEqual(graph['sampled_members'][1], 0)

    def test_cmlon_filters_worsening_and_internal_edges_without_conditioning(self):
        labels, _ = abstraction_labels(self.scores, self.edges)
        graph = quotient(self.ids, self.scores, self.counters, self.edges, labels['cmlon'], kind='cmlon')
        np.testing.assert_array_equal(graph['edges'], [[0, 2, 2, 2], [3, 2, 1, 1]])
        self.assertEqual(graph['counters'][0, 2:].sum(), 8)
        self.assertEqual(graph['internal_count'][0], 4)
        self.assertEqual(graph['excluded_count'][2], 3)
        # 4/8 remains 1/2, rather than being normalized to probability one.
        self.assertEqual(graph['edges'][0, 2:].sum() / graph['counters'][0, 2:].sum(), .5)
        maximum = quotient(self.ids, self.scores, self.counters, self.edges, labels['cmlon'], kind='cmlon', minimize=False)
        self.assertEqual(len(maximum['edges']), 1)
        self.assertEqual(maximum['edges'][0, 0], 2)

    def test_empty_transitions_and_exact_neutrality(self):
        edges = np.empty((0, 4), dtype=np.int64)
        labels, metadata = abstraction_labels(np.array([0., 1e-12]), edges)
        np.testing.assert_array_equal(labels['clon'], [0, 1])
        np.testing.assert_array_equal(labels['community'], [0, 1])
        self.assertTrue(metadata['converged'])

    def test_absolute_epsilon_includes_boundary_and_connected_chains_but_not_isolates(self):
        scores = np.array([0., .25, .5, .5, 1.])
        edges = np.array([[0, 1, 1, 0], [1, 2, 1, 0], [2, 4, 1, 0]])
        labels, metadata = abstraction_labels(scores, edges, epsilon=.25)
        np.testing.assert_array_equal(labels['clon'], [0, 0, 0, 1, 2])
        np.testing.assert_array_equal(labels['cmlon'], labels['clon'])
        self.assertEqual(metadata['epsilon'], .25)
        # A smaller epsilon must not merge the boundary links.
        np.testing.assert_array_equal(neutral_components(scores, edges, epsilon=.125), np.arange(5))
        default, _ = abstraction_labels(scores, edges)
        exact, _ = abstraction_labels(scores, edges, epsilon=0.0)
        for kind in default:
            np.testing.assert_array_equal(default[kind], exact[kind])
        # Absolute tolerance must not acquire a relative component at large fitness.
        np.testing.assert_array_equal(neutral_components(np.array([1e9, 1e9 + 1]),
            np.array([[0, 1, 1, 0]]), epsilon=.25), [0, 1])

    def test_epsilon_cmlon_uses_clon_members_and_best_fitness_with_count_conservation(self):
        scores = np.array([0., .5, 1., .25, -1.])
        edges = np.array([[0, 1, 2, 0], [1, 2, 3, 0], [2, 3, 5, 0],
                          [3, 2, 7, 0], [2, 4, 11, 0], [4, 2, 13, 0]])
        counters = np.zeros((5, 4), dtype=np.int64)
        np.add.at(counters[:, 2:], edges[:, 0], edges[:, 2:])
        labels, _ = abstraction_labels(scores, edges, epsilon=.5)
        np.testing.assert_array_equal(labels['clon'], [0, 0, 0, 1, 2])
        for minimize in (True, False):
            clon = quotient(np.arange(5), scores, counters, edges, labels['clon'],
                            kind='clon', epsilon=.5, minimize=minimize)
            cmlon = quotient(np.arange(5), scores, counters, edges, labels['cmlon'],
                             kind='cmlon', epsilon=.5, minimize=minimize)
            for field in ('archive_ids', 'member_offsets', 'member_count', 'representative_id'):
                np.testing.assert_array_equal(clon[field], cmlon[field])
            source, target = cmlon['edges'][:, :2].T
            improvement = cmlon['score'][source] - cmlon['score'][target]
            self.assertTrue(np.all((improvement if minimize else -improvement) > .5))
            kept = np.zeros(3, dtype=np.int64)
            np.add.at(kept, source, cmlon['edges'][:, 2:].sum(axis=1))
            np.testing.assert_array_equal(kept + cmlon['internal_count'] + cmlon['excluded_count'],
                                          cmlon['counters'][:, 2:].sum(axis=1))
            if minimize:
                np.testing.assert_array_equal(cmlon['edges'], [[0, 2, 11, 0]])
                np.testing.assert_array_equal(cmlon['excluded_count'], [5, 7, 13])
            self.assertEqual(cmlon['epsilon'], .5)

    def test_invalid_epsilon_is_rejected(self):
        for epsilon in (-1, np.nan, np.inf):
            with self.subTest(epsilon=epsilon):
                with self.assertRaisesRegex(ValueError, 'epsilon'):
                    abstraction_labels(self.scores, self.edges, epsilon=epsilon)
                with self.assertRaisesRegex(ValueError, 'epsilon'):
                    quotient(self.ids, self.scores, self.counters, self.edges, np.arange(5),
                             kind='cmlon', epsilon=epsilon)

    def test_community_groups_two_dense_regions_and_discloses_settings(self):
        edges = np.array([[i, j, 100, 0] for group in ([0, 1, 2], [3, 4, 5])
                          for i in group for j in group if i != j], dtype=np.int64)
        labels, meta = markov_communities(6, edges)
        self.assertEqual(len(set(labels[:3])), 1)
        self.assertEqual(len(set(labels[3:])), 1)
        self.assertNotEqual(labels[0], labels[3])
        self.assertEqual(meta['max_column'], 32)


if __name__ == '__main__':
    unittest.main()
