import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.analyzers.candidate_cooccurrence import (
    CandidateCooccurrenceAnalyzer, GlobalCandidateCooccurrenceStudyAnalyzer, candidate_mds,
)
from src.analyzers.shared_candidate_embedding import (
    candidate_encodings, load_saved_view, shared_layouts,
)
from src.experiment import OptimizationExperiment
from src.problems import BinaryOneMaxProblem


def view(vectors, metric="normalized_hamming", bounds=None):
    layout = {"individual_distance": metric}
    if bounds is not None:
        layout["distance_bounds"] = bounds
    return {"dimension": len(vectors[0]), "layout": layout,
            "nodes": [{"id": i, "encoding": v} for i, v in enumerate(vectors)]}


class SharedEmbeddingTests(unittest.TestCase):
    def test_accelerated_binary_distances_match_original_mds_exactly(self):
        for dimension in (1, 23, 1040):
            vectors = np.random.default_rng(9).integers(0, 2, size=(45, dimension), dtype=np.uint8)
            problem = BinaryOneMaxProblem(dimension=dimension)
            original, metadata = candidate_mds(vectors, problem, max_landmarks=16)
            accelerated, shared_metadata = candidate_mds(vectors, problem, max_landmarks=16,
                                                        fast_binary_distances=True)
            np.testing.assert_array_equal(original, accelerated)
            self.assertEqual(metadata, shared_metadata)

    def test_union_identity_common_bounds_and_algorithm_order(self):
        a = [[0, 0], [1, 0]]
        b = [[1, 0], [1, 1], [0, 1]]
        inputs = [(view(a), np.asarray(a)), (view(b), np.asarray(b))]
        layouts = shared_layouts(inputs, max_landmarks=3, seed=7)
        reverse = shared_layouts(inputs[::-1], max_landmarks=3, seed=7)
        self.assertEqual(layouts[0]["candidate_count"], 4)
        self.assertEqual(layouts[0]["algorithm_count"], 2)
        self.assertEqual(layouts[0]["bounds"], layouts[1]["bounds"])
        self.assertEqual(layouts[0]["candidate_coordinates"][1], layouts[1]["candidate_coordinates"][0])
        self.assertEqual(layouts, reverse[::-1])

    def test_incompatible_geometry_is_rejected(self):
        a = [[0, 0], [1, 1]]
        b = [[0, 0, 0]]
        with self.assertRaisesRegex(ValueError, "same dimension"):
            shared_layouts([(view(a), np.asarray(a)), (view(b), np.asarray(b))])
        with self.assertRaisesRegex(ValueError, "normalization bounds"):
            shared_layouts([(view(a, "normalized_l1"), np.asarray(a))])

    def test_continuous_bounds_and_degenerate_layout(self):
        a = [[-2, 0], [2, 8]]
        data = view(a, "normalized_l1", [[-2, 0], [2, 8]])
        layout = shared_layouts([(data, np.asarray(a))])[0]
        points = np.asarray(layout["candidate_coordinates"])
        self.assertAlmostEqual(np.linalg.norm(points[0] - points[1]), 1)
        zero = [[0, 0]]
        layout = shared_layouts([(view(zero), np.asarray(zero))])[0]
        self.assertEqual(layout["candidate_coordinates"], [[0., 0.]])

    def test_solution_overlays_need_coordinates_in_the_shared_axes(self):
        vectors = [[0, 0], [1, 1]]
        data = view(vectors)
        data["true_solutions"] = {"points": [{"x": 99, "y": 99}]}
        self.assertIsNone(shared_layouts([(data, np.asarray(vectors))])[0]["satisfying_coordinates"])
        data["true_solutions"]["points"][0]["encoding"] = vectors[0]
        layout = shared_layouts([(data, np.asarray(vectors))])[0]
        np.testing.assert_allclose(layout["satisfying_coordinates"][0], layout["candidate_coordinates"][0])

    def test_embedded_and_chunked_preserve_original_data_and_extensions(self):
        for data_format in ("embedded", "chunked"):
            with self.subTest(data_format=data_format), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                dirs, originals, assets, encodings = [], [], [], []
                for name, vectors in (("a", [[0, 0], [1, 0]]), ("b", [[1, 0], [1, 1]])):
                    experiment_dir = root / "setting" / name
                    run = experiment_dir / "run-a"
                    run.mkdir(parents=True)
                    (run / "status.json").write_text(json.dumps({"status": "complete"}))
                    (run / "trace.jsonl").write_text(json.dumps({"iteration": 0, "current_solutions": vectors}) + "\n")
                    experiment = OptimizationExperiment(name=name, target_runs=1,
                                                        problem=BinaryOneMaxProblem(dimension=2))
                    CandidateCooccurrenceAnalyzer(data_format=data_format).analyze_experiment(experiment, experiment_dir)
                    index = experiment_dir / "analysis/candidate_cooccurrence.json"
                    manifest, data = load_saved_view(index)
                    originals.append(copy.deepcopy(data))
                    assets.append({relative: (index.parent / relative).read_bytes()
                                   for relative in manifest.get("assets", [])})
                    html = index.with_suffix(".html")
                    html.write_text(html.read_text().replace("</body>", '<script data-local-default>window.example=true;</script></body>'))
                    dirs.append(experiment_dir)
                    encodings.append(vectors)
                analyzer = GlobalCandidateCooccurrenceStudyAnalyzer(
                    experiment_groups={"setting": {"a": "setting/a", "b": "setting/b"}},
                    shared_embedding=True)
                analyzer.analyze_study(root, dirs)
                shared = []
                for experiment_dir, original, old_assets, expected in zip(dirs, originals, assets, encodings):
                    index = experiment_dir / "analysis/candidate_cooccurrence.json"
                    manifest, data = load_saved_view(index)
                    self.assertEqual(data["nodes"], original["nodes"])
                    self.assertEqual(data["layout"], original["layout"])
                    self.assertEqual(data["generations"], original["generations"])
                    self.assertEqual(data["fitness_scale"], original["fitness_scale"])
                    np.testing.assert_array_equal(candidate_encodings(index, data), expected)
                    for relative, content in old_assets.items():
                        self.assertEqual((index.parent / relative).read_bytes(), content)
                    html = index.with_suffix(".html").read_text()
                    self.assertIn("data-local-default", html)
                    self.assertIn("let useSharedEmbedding=false", html)
                    self.assertNotIn('id="shared-embedding" type="checkbox" checked', html)
                    shared.append(data["shared_embedding"])
                    self.assertEqual(manifest.get("data_format") == "chunked", data_format == "chunked")
                self.assertEqual(shared[0]["bounds"], shared[1]["bounds"])
                # Reapplying is deterministic and must not accumulate duplicate controls or assets.
                analyzer.analyze_study(root, dirs)
                for experiment_dir in dirs:
                    index = experiment_dir / "analysis/candidate_cooccurrence.json"
                    manifest, data = load_saved_view(index)
                    self.assertEqual(index.with_suffix(".html").read_text().count('id="shared-embedding"'), 1)
                    self.assertEqual(len(manifest.get("assets", [])), len(set(manifest.get("assets", []))))
                summary = json.loads((root / "analysis/candidate_cooccurrence_global.json").read_text())
                self.assertTrue(summary["settings"]["setting"]["algorithms"]["a"]["shared_embedding"])


if __name__ == "__main__":
    unittest.main()
