from __future__ import annotations

import unittest
from unittest.mock import patch
from pathlib import Path
import json
import tempfile

import numpy as np

from src.analyzers.obn import (
    ConsecutiveSpotTransitionPolicy,
    EarthMoverPopulationSpotMatcher,
    ExactGenotypeSpotMatcher,
    MultiObjectiveHypervolumeBestSpotDetector,
    MultiObjectiveWholePopulationGenomeSpotDetector,
    MultiObjectiveSetSpotDetector,
    SpotObservation,
    WholePopulationGenomeSpotDetector,
    aggregate_spot_network,
    canonical_state_key,
    compute_ppsn_metrics_for_run,
    extract_transitions,
    graph_metrics_from_network,
    graph_metrics_table_fragment,
    obn_graph_metrics_html,
    population_earth_mover_distance,
    population_ground_cost_matrix,
    population_distance_value,
    pearson_correlation,
    suggested_initial_population_threshold,
    DEFAULT_POPULATION_DISTANCE_SPECS,
    OBN_FLAVORS,
    OBNGraphMetricsAnalyzer,
    stn_candidate_indexes,
    stn_decision_location,
    stn_uniform_weight_vectors,
)
from src.experiment import OptimizationExperiment
from src.analyzers.obn_fancy import OBNFancyAnalyzer
from src.analyzers.obn_flat import OBNFlatAnalyzer
from src.problems.base import MultiObjectiveProblem


class IdentityObjectives(MultiObjectiveProblem):
    def objectives(self, solution: np.ndarray) -> np.ndarray:
        return np.asarray(solution, dtype=float)


def observation(run: str, index: int, state: list[int] | np.ndarray) -> SpotObservation:
    return SpotObservation(
        observation_id=f"{run}:{index}",
        run_dir=run,
        run_id=run,
        run_index=0,
        sequence_index=index,
        iteration=index,
        evaluation_count=index + 1,
        state=state,
        objective_value=float(sum(np.asarray(state).reshape(-1))),
    )


class ExactGenotypeSpotMatcherTests(unittest.TestCase):
    def test_identical_genotypes_map_to_same_spot(self) -> None:
        observations = [
            observation("run-a", 0, [1, 0, 1]),
            observation("run-b", 0, np.array([1, 0, 1])),
            observation("run-b", 1, [0, 0, 1]),
        ]

        matched, spots = ExactGenotypeSpotMatcher().match(observations)

        self.assertEqual(matched[0].spot_id, matched[1].spot_id)
        self.assertNotEqual(matched[0].spot_id, matched[2].spot_id)
        self.assertEqual(len(spots), 2)

    def test_spot_ids_are_deterministic_independent_of_observation_order(self) -> None:
        first_order = [
            observation("run-a", 0, [1, 1]),
            observation("run-a", 1, [0, 0]),
        ]
        second_order = list(reversed(first_order))

        first_matched, _ = ExactGenotypeSpotMatcher().match(first_order)
        second_matched, _ = ExactGenotypeSpotMatcher().match(second_order)

        first_by_key = {
            canonical_state_key(item.observation.state): item.spot_id
            for item in first_matched
        }
        second_by_key = {
            canonical_state_key(item.observation.state): item.spot_id
            for item in second_matched
        }
        self.assertEqual(first_by_key, second_by_key)


class ContinuousPopulationDistanceTests(unittest.TestCase):
    def test_compiled_ground_costs_preserve_normalization(self) -> None:
        first = [[0.0, 1.0], [1.0, 0.0]]
        second = [[0.0, 0.0]]
        np.testing.assert_allclose(
            population_ground_cost_matrix(
                first, second, ground_distance="normalized_hamming",
                coordinate_range=1.0,
            ),
            [[0.5], [0.5]],
        )
        np.testing.assert_allclose(
            population_ground_cost_matrix(
                first, second, ground_distance="normalized_l1",
                coordinate_range=2.0,
            ),
            [[0.25], [0.25]],
        )

    def test_centroid_does_not_construct_pairwise_costs(self) -> None:
        with patch(
            "src.analyzers.obn.population_ground_cost_matrix",
            side_effect=AssertionError("centroid should not use pairwise costs"),
        ):
            self.assertAlmostEqual(
                population_distance_value(
                    [[0.0], [1.0]], [[0.0], [0.5]],
                    population_distance="centroid",
                    ground_distance="normalized_l1",
                ),
                0.25,
            )

    def test_symmetric_chamfer_averages_both_nearest_neighbor_directions(self) -> None:
        self.assertAlmostEqual(
            population_distance_value(
                [[0.0], [0.5]], [[0.0], [1.0], [3.0]],
                population_distance="symmetric_chamfer",
                ground_distance="normalized_l1",
            ),
            0.625,
        )

    def test_default_artifact_ids_are_safe_filename_components(self) -> None:
        for spec in DEFAULT_POPULATION_DISTANCE_SPECS:
            artifact_id = spec["id"]
            self.assertTrue(artifact_id)
            self.assertTrue(all(
                character.isalnum() or character in ("-", "_")
                for character in artifact_id
            ))

    def test_population_distance_family(self) -> None:
        first = [[0.0], [1.0]]
        second = [[0.0], [0.5]]
        expected = {
            "earth_mover": 0.25,
            "minimum_pairwise": 0.0,
            "centroid": 0.25,
            "symmetric_chamfer": 0.25,
            "symmetric_hausdorff": 0.5,
        }
        for name, value in expected.items():
            with self.subTest(distance=name):
                self.assertAlmostEqual(
                    population_distance_value(
                        first, second, population_distance=name,
                        ground_distance="normalized_l1", coordinate_range=1.0,
                    ), value
                )
        sinkhorn = population_distance_value(
            first, second, population_distance="sinkhorn",
            ground_distance="normalized_l1", coordinate_range=1.0,
            sinkhorn_regularization=0.05,
        )
        self.assertGreaterEqual(sinkhorn, 0.0)
        self.assertLessEqual(sinkhorn, 0.5)

    def test_unequal_set_sizes_exclude_only_exact_earth_mover(self) -> None:
        first = [[0.0, 1.0], [1.0, 0.0]]
        second = [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]
        with self.assertRaisesRegex(ValueError, "equal population sizes"):
            population_distance_value(
                first, second, population_distance="earth_mover",
                ground_distance="normalized_l1",
            )
        for name in (
            "minimum_pairwise", "centroid", "symmetric_chamfer",
            "symmetric_hausdorff", "sinkhorn",
        ):
            with self.subTest(distance=name):
                value = population_distance_value(
                    first, second, population_distance=name,
                    ground_distance="normalized_l1",
                )
                self.assertTrue(np.isfinite(value))

    def test_symmetric_hausdorff_uses_both_directions(self) -> None:
        first = [[0.0], [0.2]]
        second = [[0.0], [1.0]]
        forward = population_distance_value(
            first, second, population_distance="symmetric_hausdorff",
            ground_distance="normalized_l1",
        )
        reverse = population_distance_value(
            second, first, population_distance="symmetric_hausdorff",
            ground_distance="normalized_l1",
        )
        self.assertAlmostEqual(forward, 0.8)
        self.assertEqual(reverse, forward)


class OBNFlavorDetectorTests(unittest.TestCase):
    def test_standard_stn_uses_five_uniform_weight_vectors(self) -> None:
        weights = stn_uniform_weight_vectors(2, 5)
        np.testing.assert_allclose(
            weights,
            [[0.0, 1.0], [0.25, 0.75], [0.5, 0.5], [0.75, 0.25], [1.0, 0.0]],
        )
        problem = IdentityObjectives(
            name="identity", dimension=2, lower_bound=0.0, upper_bound=1.0,
            objective_count=2, objectives_minimize=[True, True],
        )
        self.assertEqual(stn_decision_location([0.1234, 0.9876], problem), (123, 988))

    def test_standard_stn_expands_nondominated_fronts_to_five_candidates(self) -> None:
        objectives = np.asarray([
            [0.0, 1.0], [1.0, 0.0], [0.6, 0.6],
            [0.7, 0.7], [0.8, 0.8], [0.9, 0.9],
        ])
        selected = stn_candidate_indexes(objectives, [True, True], 5)
        self.assertGreaterEqual(len(selected), 5)
        self.assertEqual(selected[:3], [0, 1, 2])

    def test_all_five_flavors_are_canonical(self) -> None:
        self.assertEqual(
            OBN_FLAVORS,
            (
                "population_genome", "archive_genome", "population_objective",
                "archive_objective", "stn_moo",
            ),
        )

    def test_archive_is_unbounded_nondominated_union_of_recorded_populations(self) -> None:
        problem = IdentityObjectives(
            name="identity", dimension=2, lower_bound=0.0, upper_bound=1.0,
            objective_count=2, objectives_minimize=[True, True],
        )
        steps = [
            {"iteration": 0, "evaluation_count": 2, "current_solutions": [[0.2, 0.8], [0.8, 0.2]]},
            {"iteration": 1, "evaluation_count": 4, "current_solutions": [[0.5, 0.5], [0.9, 0.9]]},
        ]
        observations = MultiObjectiveSetSpotDetector("archive_objective").detect(
            steps, problem, Path("run-a"), {"run_id": "a", "run_index": 0}
        )
        self.assertEqual([item.metadata["population_size"] for item in observations], [2, 3])
        self.assertEqual(
            observations[-1].metadata["archive_provenance"],
            "unbounded_nondominated_union_of_recorded_generation_populations",
        )
        self.assertNotIn([0.9, 0.9], observations[-1].state)

    def test_objective_flavor_stores_fitness_vectors_not_genomes(self) -> None:
        problem = IdentityObjectives(
            name="identity", dimension=2, lower_bound=-1.0, upper_bound=1.0,
            objective_count=2, objectives_minimize=[True, True],
        )
        steps = [{"iteration": 0, "evaluation_count": 1, "current_solutions": [[-0.5, 0.7]]}]
        item = MultiObjectiveSetSpotDetector("population_objective").detect(
            steps, problem, Path("run-a"), {}
        )[0]
        self.assertEqual(item.state, [[-0.5, 0.7]])
        self.assertEqual(item.metadata["state_space"], "objective")

    def test_graph_analysis_saves_all_flavor_artifacts(self) -> None:
        problem = IdentityObjectives(
            name="identity", dimension=2, lower_bound=0.0, upper_bound=1.0,
            objective_count=2, objectives_minimize=[True, True],
        )
        problem.metadata.update({
            "objective_lower_bounds": [0.0, 0.0],
            "objective_upper_bounds": [1.0, 1.0],
        })
        experiment = OptimizationExperiment(name="flavors", target_runs=2, problem=problem)
        with tempfile.TemporaryDirectory() as directory:
            experiment_dir = Path(directory)
            for run_index in range(2):
                run_dir = experiment_dir / f"run-{run_index}"
                run_dir.mkdir()
                (run_dir / "status.json").write_text(json.dumps({
                    "status": "complete", "run_id": str(run_index), "run_index": run_index,
                }))
                steps = [
                    {"iteration": 0, "evaluation_count": 2, "current_solutions": [[0.2, 0.8], [0.8, 0.2]]},
                    {"iteration": 1, "evaluation_count": 4, "current_solutions": [[0.5, 0.5], [0.9, 0.9]]},
                ]
                (run_dir / "trace.jsonl").write_text(
                    "".join(json.dumps(step) + "\n" for step in steps)
                )

            OBNGraphMetricsAnalyzer().analyze_experiment(experiment, experiment_dir)
            artifacts = sorted((experiment_dir / "analysis" / "obn_graphs").glob("*.json"))

            self.assertEqual(len(artifacts), 23)
            names = {path.stem for path in artifacts}
            self.assertIn("population_genome__earth_mover", names)
            self.assertIn("population_objective__earth_mover", names)
            self.assertNotIn("archive_genome__earth_mover", names)
            self.assertNotIn("archive_objective__earth_mover", names)
            self.assertIn("archive_genome__sinkhorn", names)
            self.assertIn("archive_objective__sinkhorn", names)
            self.assertIn("stn_moo__weighted_tchebycheff", names)
            population_objective = json.loads(
                (experiment_dir / "analysis" / "obn_graphs" /
                 "population_objective__sinkhorn.json").read_text()
            )
            self.assertEqual(
                population_objective["observed_objective_bounds"],
                {"lower": [0.2, 0.2], "upper": [0.9, 0.9], "observations": 8},
            )
            stn = json.loads(
                (experiment_dir / "analysis" / "obn_graphs" /
                 "stn_moo__weighted_tchebycheff.json").read_text()
            )
            self.assertEqual(len(stn["weight_vectors"]), 5)
            self.assertEqual(stn["matcher"]["location_precision"], 0.001)
            self.assertTrue(all("vectors" in node for node in stn["network"]["nodes"]))
            self.assertTrue(all("first_iteration" in node for node in stn["network"]["nodes"]))
            self.assertTrue(all("terminal_run_count" in node for node in stn["network"]["nodes"]))
            self.assertTrue(all("first_iteration" in node for node in population_objective["network"]["nodes"]))

            OBNFancyAnalyzer().analyze_experiment(experiment, experiment_dir)
            fancy_index = json.loads(
                (experiment_dir / "analysis" / "obn_fancy.json").read_text()
            )
            self.assertEqual(len(fancy_index["artifacts"]), 23)
            self.assertEqual(
                {item["flavor"] for item in fancy_index["artifacts"]},
                set(OBN_FLAVORS),
            )
            self.assertTrue(
                (experiment_dir / "analysis" / "obn_fancy.html").is_file()
            )
            fancy_html = (
                experiment_dir / "analysis" / "obn_fancy" /
                "population_genome__sinkhorn.html"
            ).read_text()
            self.assertIn('id="base-plane"', fancy_html)
            self.assertIn("Aggregated heat", fancy_html)
            self.assertIn("Aggregated fitness", fancy_html)
            self.assertIn("projectedBaseEdges", fancy_html)
            self.assertIn("selectedBaseNode", fancy_html)

            OBNFlatAnalyzer().analyze_experiment(experiment, experiment_dir)
            flat_index = json.loads(
                (experiment_dir / "analysis" / "obn_flat.json").read_text()
            )
            self.assertEqual(len(flat_index["artifacts"]), 23)
            self.assertTrue(flat_index["comparisons"])
            comparison_path = experiment_dir / "analysis" / flat_index["comparisons"][0]["html"]
            self.assertTrue(comparison_path.is_file())
            self.assertIn('id="save-png"', comparison_path.read_text())
            self.assertNotIn(
                "earth_mover",
                {item["distance"] for item in flat_index["comparisons"]},
            )
            comparison_data = json.loads(
                (experiment_dir / "analysis" / "obn_flat" /
                 "comparison__sinkhorn.json").read_text()
            )
            self.assertEqual(
                [item["flavor"] for item in comparison_data["views"]],
                ["population_genome", "population_objective",
                 "archive_genome", "archive_objective"],
            )
            stn_flat_html = (
                experiment_dir / "analysis" / "obn_flat" /
                "stn_moo__weighted_tchebycheff.html"
            ).read_text()
            self.assertIn('COMPARISON_FILE="comparison__sinkhorn.html"', stn_flat_html)
            flat_payload = json.loads(
                (experiment_dir / "analysis" / "obn_flat" /
                 "population_genome__sinkhorn.json").read_text()
            )
            self.assertTrue(all("first_iteration" in node for node in flat_payload["nodes"]))
            flat_stn = json.loads(
                (experiment_dir / "analysis" / "obn_flat" /
                 "stn_moo__weighted_tchebycheff.json").read_text()
            )
            self.assertTrue(all("terminal_run_count" in node for node in flat_stn["nodes"]))
            flat_html = (
                experiment_dir / "analysis" / "obn_flat" /
                "population_genome__sinkhorn.html"
            ).read_text()
            self.assertIn('id="color-mode"', flat_html)
            self.assertIn('id="node-layer"', flat_html)
            self.assertNotIn('id="base-plane"', flat_html)

    def test_normalized_l1_distinguishes_nearby_continuous_populations(self) -> None:
        first = [[0.0, 0.0], [1.0, 1.0]]
        nearby = [[0.1, 0.1], [0.9, 0.9]]

        self.assertAlmostEqual(
            population_earth_mover_distance(
                first, nearby, ground_distance="normalized_l1", coordinate_range=2.0
            ),
            0.05,
        )
        self.assertAlmostEqual(population_earth_mover_distance(first, nearby), 1.0)

    def test_matcher_merges_nearby_continuous_populations(self) -> None:
        first = observation("a", 0, [[0.0, 0.0], [1.0, 1.0]])
        second = observation("b", 0, [[0.1, 0.1], [0.9, 0.9]])
        first.metadata["population"] = first.state
        second.metadata["population"] = second.state

        matched, spots = EarthMoverPopulationSpotMatcher(
            threshold=0.06, ground_distance="normalized_l1", coordinate_range=2.0
        ).match([first, second])

        self.assertEqual(len(spots), 1)
        self.assertEqual(matched[0].spot_id, matched[1].spot_id)


class TransitionAggregationTests(unittest.TestCase):
    def test_transition_direction_follows_time_order(self) -> None:
        observations = [
            observation("run-a", 0, [1, 1]),
            observation("run-a", 1, [0, 0]),
        ]
        matched, _ = ExactGenotypeSpotMatcher().match(observations)

        transitions = extract_transitions(matched, ConsecutiveSpotTransitionPolicy())

        self.assertEqual(len(transitions), 1)
        self.assertEqual(transitions[0].source, matched[0].spot_id)
        self.assertEqual(transitions[0].target, matched[1].spot_id)

    def test_event_and_run_incidence_counts_are_distinct(self) -> None:
        observations = [
            observation("run-a", 0, [0]),
            observation("run-a", 1, [1]),
            observation("run-a", 2, [0]),
            observation("run-a", 3, [1]),
            observation("run-b", 0, [0]),
            observation("run-b", 1, [1]),
        ]
        matched, spots = ExactGenotypeSpotMatcher().match(observations)
        transitions = extract_transitions(matched, ConsecutiveSpotTransitionPolicy())
        network = aggregate_spot_network(spots, matched, transitions)

        edge_by_pair = {
            (edge["source"], edge["target"]): edge for edge in network["edges"]
        }
        spot_for_zero = next(
            item.spot_id
            for item in matched
            if canonical_state_key(item.observation.state) == "[0]"
        )
        spot_for_one = next(
            item.spot_id
            for item in matched
            if canonical_state_key(item.observation.state) == "[1]"
        )

        forward = edge_by_pair[(spot_for_zero, spot_for_one)]
        self.assertEqual(forward["event_count"], 3)
        self.assertEqual(forward["run_count"], 2)

    def test_stop_and_leave_counts_are_run_level_counts(self) -> None:
        observations = [
            observation("run-a", 0, [0]),
            observation("run-a", 1, [1]),
            observation("run-a", 2, [0]),
            observation("run-b", 0, [0]),
        ]
        matched, spots = ExactGenotypeSpotMatcher().match(observations)
        transitions = extract_transitions(matched, ConsecutiveSpotTransitionPolicy())
        network = aggregate_spot_network(spots, matched, transitions)

        nodes = {node["id"]: node for node in network["nodes"]}
        spot_for_zero = next(
            item.spot_id
            for item in matched
            if canonical_state_key(item.observation.state) == "[0]"
        )
        spot_for_one = next(
            item.spot_id
            for item in matched
            if canonical_state_key(item.observation.state) == "[1]"
        )

        self.assertEqual(nodes[spot_for_zero]["w_stop"], 2)
        self.assertEqual(nodes[spot_for_zero]["w_leave"], 1)
        self.assertEqual(nodes[spot_for_zero]["first_iteration"], 0)
        self.assertEqual(nodes[spot_for_one]["w_stop"], 0)
        self.assertEqual(nodes[spot_for_one]["w_leave"], 1)
        self.assertEqual(nodes[spot_for_one]["first_iteration"], 1)


class OBNGraphMetricsTests(unittest.TestCase):
    def test_standalone_metrics_html_embeds_all_distance_payloads(self) -> None:
        payloads = [
            {
                "experiment": "example",
                "artifact_id": "earth_mover",
                "artifact_label": "Earth mover",
                "runs": 20,
                "method": "method:earth_mover",
                "threshold": 0.1,
                "rows": [{"metric": "n_nodes", "displayed_graph": 3, "default_graph": 3}],
            },
            {
                "experiment": "example",
                "artifact_id": "sinkhorn",
                "artifact_label": "Sinkhorn",
                "runs": 20,
                "method": "method:sinkhorn",
                "threshold": 0.2,
                "rows": [{"metric": "n_nodes", "displayed_graph": 4, "default_graph": 4}],
            },
        ]

        html = obn_graph_metrics_html(payloads)

        self.assertIn('id="distance-select"', html)
        self.assertIn('"artifact_id":"earth_mover"', html)
        self.assertIn('"artifact_id":"sinkhorn"', html)
        self.assertIn("showPayload", html)

    def test_standalone_metrics_html_links_problem_description(self) -> None:
        payload = {
            "experiment": "uf9",
            "artifact_id": "earth_mover",
            "artifact_label": "Earth mover",
            "runs": 20,
            "method": "method:earth_mover",
            "threshold": 0.1,
            "rows": [],
        }
        description = {
            "artifact": "cec2009_uf.md",
            "short": "Alice maps the unit cube to the canonical domain.",
            "markdown": "# Domain\n\nImplemented by [jMetalPy](https://github.com/jMetal/jMetalPy).",
        }

        rendered = obn_graph_metrics_html(payload, description=description)

        self.assertIn("Alice maps the unit cube", rendered)
        self.assertIn('id="problem-description-dialog"', rendered)
        self.assertIn("problem_descriptions/cec2009_uf.md", rendered)

    def test_aggregate_metrics_describe_one_complete_graph(self) -> None:
        network = {
            "nodes": [
                {"id": "a", "objective": {"mean": 3.0}, "observation_count": 2, "w_merged": 1},
                {"id": "b", "objective": {"mean": 2.0}, "observation_count": 3, "w_merged": 2},
                {"id": "c", "objective": {"mean": 1.0}, "observation_count": 5, "w_merged": 7},
            ],
            "edges": [
                {"source": "a", "target": "b"},
                {"source": "b", "target": "c"},
                {"source": "c", "target": "c"},
            ],
        }

        metrics = graph_metrics_from_network(network, minimize=True)

        self.assertEqual(metrics["n_nodes"], 3)
        self.assertEqual(metrics["n_edges"], 2)
        self.assertEqual(metrics["n_best"], 1)
        self.assertEqual(metrics["avg_path_best"], 2.0)
        self.assertEqual(metrics["count_best"], 0.5)
        self.assertEqual(metrics["best_basin_weight"], 0.7)

    def test_metrics_table_compares_displayed_and_default_graphs(self) -> None:
        payload = {
            "threshold": 0.125,
            "rows": [
                {"metric": "n_nodes", "displayed_graph": 8, "default_graph": 12}
            ],
        }

        html = graph_metrics_table_fragment(payload)

        self.assertIn("Displayed graph", html)
        self.assertIn("Default graph", html)
        self.assertNotIn("Average", html)
        self.assertNotIn("Median", html)
        self.assertNotIn("Correlation", html)
        self.assertIn('data-graph-metric="n_nodes"', html)

    def test_ppsn_metrics_match_directed_source_to_best_formulas(self) -> None:
        observations = [
            observation("run-a", 0, [3]),
            observation("run-a", 1, [2]),
            observation("run-a", 2, [1]),
        ]
        matched, spots = ExactGenotypeSpotMatcher().match(observations)
        transitions = extract_transitions(matched, ConsecutiveSpotTransitionPolicy())

        metrics = compute_ppsn_metrics_for_run(
            matched,
            transitions,
            {spot.spot_id: spot for spot in spots},
            objective_count=1,
            objectives_minimize=[True],
        )

        self.assertEqual(metrics["n_nodes"], 3)
        self.assertEqual(metrics["n_edges"], 2)
        self.assertEqual(metrics["n_sources"], 1)
        self.assertEqual(metrics["n_sinks"], 1)
        self.assertEqual(metrics["n_components"], 1)
        self.assertEqual(metrics["prop_reach_best"], 1.0)
        self.assertEqual(metrics["avg_path_best"], 2.0)
        self.assertEqual(metrics["prop_improving"], 1.0)
        self.assertEqual(metrics["prop_worsening"], 0.0)

    def test_ppsn_metrics_use_r_no_edge_fallback(self) -> None:
        observations = [observation("run-a", 0, [1])]
        matched, spots = ExactGenotypeSpotMatcher().match(observations)

        metrics = compute_ppsn_metrics_for_run(
            matched,
            [],
            {spot.spot_id: spot for spot in spots},
            objective_count=1,
            objectives_minimize=[True],
        )

        self.assertEqual(metrics["n_nodes"], 1)
        self.assertEqual(metrics["n_edges"], 0)
        self.assertEqual(metrics["density"], 0.0)
        self.assertEqual(metrics["prop_reach_best"], 1.0)
        self.assertEqual(metrics["avg_path_best"], 0.0)

    def test_pearson_correlation_ignores_missing_values(self) -> None:
        value = pearson_correlation([1.0, None, 2.0, 3.0], [3.0, 7.0, 2.0, 1.0])

        self.assertAlmostEqual(value, -1.0)


class WholePopulationMethodTests(unittest.TestCase):
    def test_whole_population_detector_sorts_and_preserves_population_rows(self) -> None:
        class Problem:
            minimize = False

            def evaluate(self, solution):
                return float(sum(solution))

        steps = [
            {
                "iteration": 0,
                "evaluation_count": 3,
                "current_solutions": [[1, 1], [0, 1], [0, 0]],
            }
        ]

        observations = WholePopulationGenomeSpotDetector().detect(
            steps,
            Problem(),
            run_dir=__import__("pathlib").Path("run-a"),
            status={"run_id": "run-a", "run_index": 0},
        )

        self.assertEqual(observations[0].state, [[0, 0], [0, 1], [1, 1]])
        self.assertEqual(
            observations[0].metadata["population"],
            [[0, 0], [0, 1], [1, 1]],
        )
        self.assertEqual(observations[0].objective_value, 2.0)

    def test_whole_population_detector_respects_minimization_direction(self) -> None:
        class Problem:
            minimize = True

            def evaluate(self, solution):
                return float(sum(solution))

        observations = WholePopulationGenomeSpotDetector().detect(
            [
                {
                    "iteration": 0,
                    "evaluation_count": 3,
                    "current_solutions": [[1, 1], [0, 1], [0, 0]],
                }
            ],
            Problem(),
            run_dir=__import__("pathlib").Path("run-a"),
            status={"run_id": "run-a", "run_index": 0},
        )

        self.assertEqual(observations[0].objective_value, 0.0)

    def test_population_emd_uses_minimum_matching(self) -> None:
        first = [[0, 0], [1, 1]]
        second = [[1, 1], [0, 1]]

        distance = population_earth_mover_distance(first, second)

        self.assertEqual(distance, 0.25)

    def test_earth_mover_matcher_merges_close_population_observations(self) -> None:
        first = observation("run-a", 0, [0, 0, 1, 1])
        second = observation("run-b", 0, [0, 1, 1, 1])
        first.metadata["population"] = [[0, 0], [1, 1]]
        second.metadata["population"] = [[0, 1], [1, 1]]

        matched, spots = EarthMoverPopulationSpotMatcher(threshold=0.25).match(
            [first, second]
        )

        self.assertEqual(len(spots), 1)
        self.assertEqual(matched[0].spot_id, matched[1].spot_id)


class MultiObjectiveOBNDetectorTests(unittest.TestCase):
    def test_hv_best_detector_records_objective_vector_metadata(self) -> None:
        class Problem:
            objective_count = 2
            objectives_minimize = [False, False]

            def evaluate(self, solution):
                return np.asarray(solution, dtype=float)

        steps = [
            {
                "iteration": 0,
                "evaluation_count": 3,
                "current_solutions": [[0.2, 0.9], [0.8, 0.3], [0.4, 0.4]],
            }
        ]

        observations = MultiObjectiveHypervolumeBestSpotDetector().detect(
            steps,
            Problem(),
            run_dir=__import__("pathlib").Path("run-a"),
            status={"run_id": "run-a", "run_index": 0},
        )

        self.assertEqual(len(observations), 1)
        self.assertIn("objective_vector", observations[0].metadata)
        self.assertIn("pareto_front_size", observations[0].metadata)
        self.assertGreaterEqual(observations[0].objective_value, 0.0)

    def test_multi_objective_whole_population_uses_population_hypervolume(self) -> None:
        class Problem:
            objective_count = 2
            objectives_minimize = [False, False]

            def evaluate(self, solution):
                return np.asarray(solution, dtype=float)

        observations = MultiObjectiveWholePopulationGenomeSpotDetector().detect(
            [
                {
                    "iteration": 0,
                    "evaluation_count": 3,
                    "current_solutions": [[0.2, 0.9], [0.8, 0.3], [0.4, 0.4]],
                }
            ],
            Problem(),
            run_dir=__import__("pathlib").Path("run-a"),
            status={"run_id": "run-a", "run_index": 0},
        )

        self.assertEqual(len(observations), 1)
        self.assertEqual(
            observations[0].metadata["state_encoding"],
            "lexicographically_sorted_multiset",
        )
        self.assertGreater(observations[0].metadata["population_hypervolume"], 0.0)

    def test_suggested_threshold_sits_below_first_initial_population_merge(self) -> None:
        observations = [
            observation("run-a", 0, [0, 0, 0, 0]),
            observation("run-b", 0, [0, 1, 0, 1]),
            observation("run-c", 0, [1, 1, 1, 1]),
            observation("run-a", 1, [0, 0, 0, 1]),
        ]
        observations[0].metadata["population"] = [[0, 0], [0, 0]]
        observations[1].metadata["population"] = [[0, 1], [0, 1]]
        observations[2].metadata["population"] = [[1, 1], [1, 1]]
        observations[3].metadata["population"] = [[0, 0], [0, 1]]

        threshold = suggested_initial_population_threshold(observations)

        self.assertIsNotNone(threshold)
        self.assertLess(threshold, 0.5)
        self.assertGreater(threshold, 0.49)


if __name__ == "__main__":
    unittest.main()
