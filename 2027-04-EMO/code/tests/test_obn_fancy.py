from __future__ import annotations

import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from src.analyzers.obn import (
    SpotObservation,
    analysis_method_from_spec,
    load_or_build_population_obn_cache,
)
from src.analyzers.obn_fancy import (
    base_plane_fitness_graph,
    classical_mds_distances,
    fancy_network_data,
    fancy_network_data_from_artifact,
    render_artifact_selector,
)
from src.problems.base import MultiObjectiveProblem


class TwoObjectiveBox(MultiObjectiveProblem):
    def __post_init__(self) -> None:
        self.metadata.update({
            "objective_lower_bounds": [0.0, 0.0],
            "objective_upper_bounds": [8.0, 8.0],
        })
        super().__post_init__()

    def objectives(self, solution: np.ndarray) -> np.ndarray:
        return np.array([np.sum((solution + 1.0) ** 2), np.sum((solution - 1.0) ** 2)])


class ThreeObjectiveIdentity(MultiObjectiveProblem):
    def objectives(self, solution: np.ndarray) -> np.ndarray:
        return np.asarray(solution, dtype=float)


def observation(run: str, sequence: int, population: list[list[float]]) -> SpotObservation:
    return SpotObservation(
        observation_id=f"{run}:{sequence}",
        run_dir=run,
        run_id=run,
        run_index=0 if run == "a" else 1,
        sequence_index=sequence,
        iteration=sequence,
        evaluation_count=(sequence + 1) * 2,
        state=[value for individual in population for value in individual],
        objective_value=0.0,
        metadata={"population": population},
    )


class OBNFancyTests(unittest.TestCase):
    def test_mds_recovers_two_point_distance(self) -> None:
        coordinates, fit = classical_mds_distances(np.array([[0.0, 2.0], [2.0, 0.0]]))
        self.assertAlmostEqual(float(np.linalg.norm(coordinates[0] - coordinates[1])), 2.0)
        self.assertAlmostEqual(fit, 1.0)

    def test_centroid_quality_and_weights(self) -> None:
        problem = TwoObjectiveBox(name="test", dimension=2, lower_bound=-1.0, upper_bound=1.0)
        first = [[-0.8, -0.8], [0.8, 0.8]]
        second = [[-0.3, -0.3], [0.3, 0.3]]
        observations = [
            observation("a", 0, first),
            observation("a", 1, first),
            observation("b", 0, first),
            observation("b", 1, second),
        ]
        data = fancy_network_data(problem, observations)
        self.assertEqual(data["statistics"]["spots"], 2)
        self.assertEqual(data["statistics"]["runs"], 2)
        by_id = {node["id"]: node for node in data["nodes"]}
        first_spot = by_id["spot-000001"]
        self.assertEqual(first_spot["observation_count"], 3)
        self.assertEqual(first_spot["w_stop"], 1)
        self.assertEqual(first_spot["w_leave"], 1)
        self.assertEqual(first_spot["w_merged"], 1)
        np.testing.assert_allclose(first_spot["centroid_population"], first)
        self.assertAlmostEqual(first_spot["z"], first_spot["hypervolume"] / 64.0)
        self.assertTrue(all(np.isfinite([node["x"], node["y"], node["z"]]).all() for node in data["nodes"]))

    def test_shared_population_obn_cache_is_reused(self) -> None:
        problem = TwoObjectiveBox(name="test", dimension=2, lower_bound=-1.0, upper_bound=1.0)
        observations = [
            observation("run-a", 0, [[-0.8, -0.8], [0.8, 0.8]]),
            observation("run-a", 1, [[-0.3, -0.3], [0.3, 0.3]]),
        ]
        method = analysis_method_from_spec(
            "multi_objective_whole_population_genome/earths_mover_continuous"
        )
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "obn_population_cache.json"
            run_dirs = [Path(directory) / "run-a"]
            with patch(
                "src.analyzers.obn.collect_observations",
                return_value=observations,
            ) as collect:
                first, first_hit = load_or_build_population_obn_cache(
                    cache_path, run_dirs, problem, method
                )
            self.assertFalse(first_hit)
            self.assertEqual(collect.call_count, 1)
            with patch(
                "src.analyzers.obn.collect_observations",
                side_effect=AssertionError("cache should avoid rebuilding"),
            ):
                second, second_hit = load_or_build_population_obn_cache(
                    cache_path, run_dirs, problem, method
                )
            self.assertTrue(second_hit)
            self.assertEqual(second, first)

    def test_two_objective_flavor_uses_direct_objective_layout(self) -> None:
        problem = TwoObjectiveBox(name="test", dimension=2, lower_bound=-1.0, upper_bound=1.0)
        artifact = set_artifact(
            "population_objective",
            {"spot-000001": [[1.0, 4.0], [3.0, 2.0]], "spot-000002": [[2.0, 1.0]]},
        )

        data = fancy_network_data_from_artifact(problem, artifact)

        self.assertEqual(data["layout_mode"], "objective_space_2d")
        self.assertEqual(data["mds_explained_positive_eigenvalue_fraction"], 1.0)
        self.assertTrue(all(node["z"] == 0.0 for node in data["nodes"]))
        self.assertEqual(data["nodes"][0]["objective_centroid"], [2.0, 3.0])
        self.assertEqual(data["base_plane"]["default"], "empty_grid")
        self.assertEqual(data["base_plane"]["resolution"], [100, 100])
        self.assertEqual(data["base_plane"]["coordinate_system"], "world_space_base_plane")
        self.assertEqual(data["base_plane"]["axis_labels"], ["f1", "f2"])
        self.assertFalse(data["base_plane"]["options"][-1]["available"])
        self.assertEqual(data["sidebar"]["aggregation"]["parameter_label"], "Spot threshold")
        self.assertEqual(data["sidebar"]["aggregation"]["parameter_value"], 0.1)

    def test_three_objective_flavor_uses_mds(self) -> None:
        problem = ThreeObjectiveIdentity(
            name="three", dimension=3, lower_bound=0.0, upper_bound=1.0,
            objective_count=3, objectives_minimize=[True, True, True],
        )
        artifact = set_artifact(
            "archive_objective",
            {"spot-000001": [[0.1, 0.8, 0.5]], "spot-000002": [[0.8, 0.1, 0.5], [0.4, 0.4, 0.4]]},
            distance="sinkhorn",
        )

        data = fancy_network_data_from_artifact(problem, artifact)

        self.assertEqual(data["layout_mode"], "set_distance_mds")
        self.assertEqual(data["objective_count"], 3)
        self.assertTrue(all(np.isfinite([node["x"], node["y"]]).all() for node in data["nodes"]))

    def test_stn_sidebar_describes_location_merging_epsilon(self) -> None:
        problem = TwoObjectiveBox(name="test", dimension=2, lower_bound=-1.0, upper_bound=1.0)
        artifact = set_artifact(
            "stn_moo",
            {"location-000001": [[-0.5, 0.5]], "location-000002": [[0.5, -0.5]]},
        )
        artifact["state_space"] = "genome"
        artifact["matcher"] = {
            "type": "stn_moo_decomposition",
            "location_precision": 0.001,
            "ground_distance": "normalized_l1",
            "weight_vector_count": 5,
        }

        data = fancy_network_data_from_artifact(problem, artifact)

        sidebar = data["sidebar"]
        self.assertEqual(data["layout_mode"], "decision_space_pca")
        self.assertEqual(sidebar["statistics"]["nodes_label"], "locations")
        self.assertEqual(sidebar["aggregation"]["heading"], "Location merging")
        self.assertEqual(sidebar["aggregation"]["parameter_label"], "Merging epsilon")
        self.assertEqual(sidebar["aggregation"]["parameter_value"], 0.001)
        self.assertIn("normalized decision coordinates", sidebar["aggregation"]["description"])

    def test_study_fitness_scale_controls_height_and_sidebar_provenance(self) -> None:
        problem = ThreeObjectiveIdentity(
            name="three", dimension=3, lower_bound=0.0, upper_bound=1.0,
            objective_count=3, objectives_minimize=[True, True, True],
        )
        artifact = set_artifact(
            "population_objective",
            {"spot-000001": [[0.2, 0.3, 0.4]], "spot-000002": [[0.6, 0.5, 0.4]]},
            distance="sinkhorn",
        )
        scale = {
            "lower_bounds": [0.0, 0.0, 0.0],
            "upper_bounds": [1.0, 1.0, 1.0],
            "artifact": "analysis/fancy_fitness_scales.json",
        }

        data = fancy_network_data_from_artifact(problem, artifact, fitness_scale=scale)

        self.assertTrue(all(0.0 < node["z"] <= 1.0 for node in data["nodes"]))
        self.assertEqual(data["fitness_scale"]["source"], "study_artifact")
        self.assertEqual(
            data["sidebar"]["fitness_scaling"]["summary"],
            "Study-wide reference box",
        )
        self.assertEqual(
            data["sidebar"]["fitness_scaling"]["artifact"],
            "analysis/fancy_fitness_scales.json",
        )

    def test_fitness_graph_uses_shared_observations_in_main_mds(self) -> None:
        main = set_artifact(
            "population_genome",
            {"spot-000001": [[0.0]], "spot-000002": [[1.0]]},
        )
        main["observation_spots"] = {"run:0": "spot-000001", "run:1": "spot-000002"}
        objective = set_artifact(
            "population_objective",
            {"objective-000001": [[0.2, 0.8]]},
        )
        objective["observation_spots"] = {
            "run:0": "objective-000001", "run:1": "objective-000001",
        }
        main_nodes = [
            {"id": "spot-000001", "x": -1.0, "y": 0.5},
            {"id": "spot-000002", "x": 1.0, "y": -0.5},
        ]

        graph = base_plane_fitness_graph(main, objective, main_nodes)

        self.assertIsNotNone(graph)
        self.assertEqual(graph["alignment"], "mean_main_mds_position_of_shared_run_generation_observations")
        self.assertEqual(graph["nodes"][0]["x"], 0.0)
        self.assertEqual(graph["nodes"][0]["y"], 0.0)
        self.assertEqual(graph["nodes"][0]["shared_observations"], 2)
        self.assertEqual(
            graph["nodes"][0]["main_spots"],
            [
                {"id": "spot-000001", "observations": 1},
                {"id": "spot-000002", "observations": 1},
            ],
        )

    def test_selector_exposes_separate_flavor_and_distance_controls(self) -> None:
        rendered = render_artifact_selector("Example", [
            {"label": "Population · genome · Earth mover", "flavor": "population_genome", "flavor_label": "Population · genome", "distance": "earth_mover", "html": "a.html"},
            {"label": "Archive · genome · Sinkhorn", "flavor": "archive_genome", "flavor_label": "Archive · genome", "distance": "sinkhorn", "html": "b.html"},
        ])
        self.assertIn('id="flavor"', rendered)
        self.assertIn('id="distance"', rendered)
        self.assertIn("archive_genome", rendered)
        self.assertIn("flavor.value='population_genome'", rendered)
        self.assertIn("refreshDistances('sinkhorn')", rendered)


def set_artifact(
    flavor: str,
    sets: dict[str, list[list[float]]],
    *,
    distance: str = "centroid",
) -> dict:
    spot_ids = list(sets)
    return {
        "method": f"test/{flavor}",
        "flavor": flavor,
        "state_space": "objective" if flavor.endswith("_objective") else "genome",
        "threshold": 0.1,
        "matcher": {
            "type": "population_distance",
            "population_distance": distance,
            "ground_distance": "normalized_l1",
            "coordinate_range": 8.0,
            "sinkhorn_regularization": 0.05,
            "sinkhorn_iterations": 200,
        },
        "spot_ids": spot_ids,
        "representative_sets": sets,
        "representative_rules": {spot_id: "online_representative_set" for spot_id in spot_ids},
        "network": {
            "nodes": [
                {"id": spot_id, "observation_count": 1, "w_stop": 1, "w_leave": 0, "w_merged": 0, "objective": {"mean": 0.0}}
                for spot_id in spot_ids
            ],
            "edges": [],
            "statistics": {"runs": 1, "spots": len(spot_ids), "edges": 0},
        },
    }


if __name__ == "__main__":
    unittest.main()
