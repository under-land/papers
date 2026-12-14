from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.analyzers.lons import classical_mds, write_lon_radius_html


class InteractiveLandscapeTests(unittest.TestCase):
    def test_classical_mds_preserves_two_dimensional_euclidean_distances(self):
        matrix = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])

        coordinates = classical_mds(matrix)

        expected = np.linalg.norm(matrix[:, None, :] - matrix[None, :, :], axis=2)
        actual = np.linalg.norm(
            coordinates[:, None, :] - coordinates[None, :, :], axis=2
        )
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_html_embeds_scalar_fitness_and_search_landscapes(self):
        html = self.render_html(population_shape=None)

        self.assertIn('"label":"Fitness scale (1D)"', html)
        self.assertIn('"id":"search"', html)
        self.assertNotIn('"id":"population"', html)
        self.assertIn("Open fixed landscape view", html)
        self.assertIn('landscapeSelector.on("change"', html)
        self.assertIn("landscapeMode=landscapeSelector.property", html)

    def test_population_html_adds_whole_population_landscape(self):
        html = self.render_html(population_shape=(2, 2))

        self.assertIn('"id":"population"', html)
        self.assertIn('"populationShape":[2,2]', html)

    def render_html(self, population_shape):
        panels = [
            {
                "radius": 1.0,
                "node_data": {
                    0: {
                        "value": 1.0,
                        "assigned_samples": 2,
                        "visits": 1,
                        "solution": np.array([0.0, 1.0, 2.0, 3.0]),
                    },
                    1: {
                        "value": 2.0,
                        "assigned_samples": 1,
                        "visits": 0,
                        "solution": np.array([1.0, 2.0, 3.0, 4.0]),
                    },
                },
                "edge_counts": {(1, 0): 1},
                "visualized_node_ids": [0, 1],
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "interactive.html"
            write_lon_radius_html(
                path,
                panels,
                minimize=True,
                experiment_name="example",
                sample_count=2,
                sample_seed=1,
                solution_dimension=4,
                max_visualized_nodes=2,
                basin_count_filename="counts.png",
                population_shape=population_shape,
            )
            return path.read_text(encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
