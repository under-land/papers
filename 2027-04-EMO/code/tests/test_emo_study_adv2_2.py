from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from exp.emo_study_adv2_2.common import (
    ALL_ALGORITHMS,
    COCO_PROBLEM_NAMES,
    DBMOPP_INSTANCES,
    GRAPH_FLAVORS,
    ITERATIONS,
    POPULATION_SIZE,
    PROBLEM_NAMES,
    CHAMFER_ONLY,
    TARGET_RUNS,
    UF_BIOBJECTIVE,
)
from src.analyzers import GlobalFlatStudyAnalyzer, OBNFlatAnalyzer, OBNGraphArtifactsAnalyzer
from src.analyzers.obn import (
    MatchedSpotObservation, SpotDefinition, SpotObservation,
    population_distance_between_observations, population_from_observation,
)
from src.analyzers.obn_matrix import (
    connected_distance_spots, initial_thresholds, internal_entry_indexes,
    internal_spot_network, observation_distance_matrix,
)
from src.experiment import OptimizationExperiment
from src.problems.base import MultiObjectiveProblem
from src.runner import ExperimentRunner, load_experiment, load_study


STUDY_DIR = Path(__file__).resolve().parents[1] / "exp" / "emo_study_adv2_2"


class IdentityObjectives(MultiObjectiveProblem):
    def objectives(self, solution: np.ndarray) -> np.ndarray:
        return np.asarray(solution, dtype=float)


class EMOStudyAdv22Tests(unittest.TestCase):
    def test_requested_problem_subset_and_three_algorithms(self) -> None:
        self.assertEqual((len(DBMOPP_INSTANCES), len(UF_BIOBJECTIVE), len(COCO_PROBLEM_NAMES)), (20, 14, 92))
        self.assertEqual(len(PROBLEM_NAMES), 126)
        self.assertEqual(len(set(PROBLEM_NAMES)), 126)
        self.assertNotIn("uf8_d10", PROBLEM_NAMES)
        self.assertIn("uf5_d10", PROBLEM_NAMES)
        self.assertIn("uf7_d30", PROBLEM_NAMES)
        directories = ExperimentRunner(STUDY_DIR).discover_experiments(STUDY_DIR)
        self.assertEqual(len(directories), 378)
        for name in PROBLEM_NAMES:
            self.assertEqual({path.name for path in directories if path.parent.name == name}, set(ALL_ALGORITHMS))

    def test_representative_configuration_has_only_flat_chamfer_analysis(self) -> None:
        for name in ("dbmopp_l0_d1", "uf5_d10", "uf7_d30", "bbob_biobj_f01", "bbob_biobj_f92"):
            for algorithm in ALL_ALGORITHMS:
                with self.subTest(name=name, algorithm=algorithm):
                    experiment = load_experiment(STUDY_DIR / name / algorithm / "setup.py")
                    try:
                        self.assertEqual((experiment.target_runs, experiment.max_iterations), (TARGET_RUNS, ITERATIONS))
                        self.assertEqual(experiment.optimizer.population_size, POPULATION_SIZE)
                        self.assertEqual([item.name for item in experiment.run_analyzers], ["computed_objective_bounds"])
                        graph, flat = experiment.experiment_analyzers
                        self.assertEqual(graph.name, "obn_graph_artifacts")
                        self.assertEqual(graph.distance_specs, CHAMFER_ONLY)
                        self.assertEqual(graph.flavors, GRAPH_FLAVORS)
                        self.assertEqual(graph.merging_rule, "full_matrix")
                        self.assertFalse(graph.compute_metrics)
                        self.assertEqual(flat.name, "obn_flat")
                        self.assertTrue(flat.requires_computed_bounds)
                        self.assertFalse(flat.analyzer.include_graph_metrics)
                    finally:
                        close = getattr(experiment.problem, "close", None)
                        if close is not None:
                            close()
        study = load_study(STUDY_DIR / "setup.py")
        self.assertEqual([item.name for item in study.analyzers], ["fancy_fitness_scales", "obn_flat_global"])
        self.assertEqual(set(study.analyzers[1].experiment_groups), set(PROBLEM_NAMES))

    def test_artifact_only_graphs_feed_flat_and_both_comparison_exports(self) -> None:
        problem = IdentityObjectives(
            name="identity", dimension=2, lower_bound=0.0, upper_bound=1.0,
            objective_count=2, objectives_minimize=[True, True],
        )
        problem.metadata.update({"objective_lower_bounds": [0.0, 0.0], "objective_upper_bounds": [1.0, 1.0]})
        experiment = OptimizationExperiment(name="artifact_only", target_runs=2, problem=problem)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(2):
                run_dir = root / f"run-{index}"
                run_dir.mkdir()
                (run_dir / "status.json").write_text(json.dumps({
                    "status": "complete", "run_id": str(index), "run_index": index,
                }), encoding="utf-8")
                steps = [
                    {"iteration": 0, "evaluation_count": 2, "current_solutions": [[0.2, 0.8], [0.8, 0.2]]},
                    {"iteration": 1, "evaluation_count": 4, "current_solutions": [[0.5, 0.5], [0.9, 0.9]]},
                ]
                (run_dir / "trace.jsonl").write_text(
                    "".join(json.dumps(step) + "\n" for step in steps), encoding="utf-8",
                )
            with patch("src.analyzers.obn.graph_metrics_from_network", side_effect=AssertionError("metric computation")), patch(
                "src.analyzers.obn_fancy.graph_metrics_from_network", side_effect=AssertionError("metric computation")
            ):
                OBNGraphArtifactsAnalyzer(
                    method_name="multi_objective_whole_population_genome/earths_mover_continuous",
                    distance_specs=CHAMFER_ONLY,
                    flavors=GRAPH_FLAVORS,
                ).analyze_experiment(experiment, root)
                OBNFlatAnalyzer(include_graph_metrics=False).analyze_experiment(experiment, root)
            analysis = root / "analysis"
            self.assertEqual(len(list((analysis / "obn_graphs").glob("*.json"))), 5)
            self.assertFalse((analysis / "obn_graph_metrics").exists())
            self.assertFalse((analysis / "obn_graph_metrics.html").exists())
            self.assertFalse((analysis / "obn_fancy").exists())
            index = json.loads((analysis / "obn_flat.json").read_text(encoding="utf-8"))
            self.assertEqual(len(index["artifacts"]), 5)
            self.assertEqual([item["distance"] for item in index["comparisons"]], ["symmetric_chamfer"])
            comparison = (analysis / "obn_flat" / "comparison__symmetric_chamfer.html").read_text(encoding="utf-8")
            self.assertIn('id="save-png"', comparison)
            self.assertIn('id="save-plain-png"', comparison)
            view = json.loads((analysis / "obn_flat" / "population_genome__symmetric_chamfer.json").read_text(encoding="utf-8"))
            self.assertEqual(view["metric_values"], {})

    def test_full_matrix_merging_is_transitive_and_calibrates_both_rules(self) -> None:
        observations = [
            SpotObservation(
                observation_id=f"run-{index}:000000", run_dir=f"run-{index}",
                run_id=None, run_index=index, sequence_index=0, iteration=0,
                evaluation_count=1, state=[[float(index)]],
                metadata={"population": [[float(index)]]},
            )
            for index in range(3)
        ]
        distances = np.asarray([[0.0, 0.8, 2.0], [0.8, 0.0, 0.8], [2.0, 0.8, 0.0]])
        matched, spots, medoids = connected_distance_spots(observations, distances, 0.8)
        self.assertEqual(len(spots), 1)
        self.assertEqual(len({item.spot_id for item in matched}), 1)
        self.assertEqual(medoids[spots[0].spot_id], observations[1].observation_id)
        thresholds = initial_thresholds(distances, [0, 2])
        self.assertAlmostEqual(thresholds["show_all_init"]["value"], 1.999)
        self.assertAlmostEqual(thresholds["estimate_init"]["value"], 1.0)

    def test_matrix_resumes_after_missing_metadata_without_recomputing(self) -> None:
        observations = [
            SpotObservation(
                observation_id=f"run-{index}:000000", run_dir=f"run-{index}",
                run_id=None, run_index=index, sequence_index=0, iteration=0,
                evaluation_count=1, state=[[float(index)]],
                metadata={"population": [[float(index)]]},
            )
            for index in range(2)
        ]
        options = dict(
            flavor="population_genome", distance_id="symmetric_chamfer",
            population_distance="symmetric_chamfer", ground_distance="normalized_l1",
            coordinate_range=2.0, sinkhorn_regularization=0.05,
            sinkhorn_iterations=20,
        )
        with tempfile.TemporaryDirectory() as directory:
            analysis = Path(directory)
            matrix, metadata = observation_distance_matrix(analysis, observations, **options)
            self.assertTrue(np.isfinite(matrix).all())
            (analysis / metadata).unlink()
            with patch(
                "src.analyzers.obn_matrix.population_distance_between_observations",
                side_effect=AssertionError("saved pair was recomputed"),
            ), patch(
                "src.analyzers.obn_matrix.population_from_observation",
                side_effect=AssertionError("completed matrix prepared populations again"),
            ):
                resumed, same_metadata = observation_distance_matrix(
                    analysis, observations, **options
                )
            self.assertEqual(same_metadata, metadata)
            self.assertTrue(np.array_equal(matrix, resumed))

    def test_matrix_prepares_populations_once_and_resumes_partial_pairs(self) -> None:
        observations = [
            SpotObservation(
                observation_id=f"run-{index}:000000", run_dir=f"run-{index}",
                run_id=None, run_index=index, sequence_index=0, iteration=0,
                evaluation_count=1, state=[[float(index), float(index + 1)]],
                metadata={"population": [[float(index), float(index + 1)]]},
            )
            for index in range(4)
        ]
        options = dict(
            flavor="population_genome", distance_id="symmetric_chamfer",
            population_distance="symmetric_chamfer", ground_distance="normalized_l1",
            coordinate_range=4.0, sinkhorn_regularization=0.05,
            sinkhorn_iterations=20,
        )
        actual_distance = population_distance_between_observations
        attempts = 0

        def interrupted(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 3:
                raise RuntimeError("interrupted")
            self.assertIsInstance(kwargs["prepared_populations"][args[0].observation_id], np.ndarray)
            return actual_distance(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            analysis = Path(directory)
            with patch("src.analyzers.obn_matrix.MATRIX_FLUSH_ROWS", 2), patch(
                "src.analyzers.obn_matrix.population_from_observation",
                wraps=population_from_observation,
            ) as prepare, patch(
                "src.analyzers.obn_matrix.population_distance_between_observations",
                side_effect=interrupted,
            ):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    observation_distance_matrix(analysis, observations, **options)
            self.assertEqual(prepare.call_count, len(observations))
            saved = next((analysis / "obn_distances").glob("*.npy"))
            partial = np.load(saved)
            self.assertEqual(np.count_nonzero(np.isfinite(partial)) - len(observations), 4)
            with patch("src.analyzers.obn_matrix.population_distance_between_observations",
                       wraps=actual_distance) as calculate:
                matrix, metadata = observation_distance_matrix(analysis, observations, **options)
            self.assertEqual(calculate.call_count, 4)
            self.assertTrue(np.isfinite(matrix).all())
            self.assertTrue(np.array_equal(matrix, matrix.T))
            self.assertEqual(json.loads((analysis / metadata).read_text())["status"], "complete")

    def test_connected_components_include_zero_distance_pairs_without_trajectory_edges(self) -> None:
        observations = [
            SpotObservation(
                observation_id=f"item-{index}", run_dir=f"run-{index}",
                run_id=None, run_index=index, sequence_index=0, iteration=0,
                evaluation_count=1, state=[[float(index)]],
                metadata={"population": [[float(index)]]},
            )
            for index in range(4)
        ]
        matrix = np.asarray([
            [0.0, 0.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 3.0],
            [2.0, 0.0, 0.0, 3.0],
            [3.0, 3.0, 3.0, 0.0],
        ])
        matched, spots, medoids = connected_distance_spots(observations, matrix, 0.0)
        self.assertEqual(len(spots), 2)
        self.assertEqual([item.spot_id for item in matched[:3]], [spots[0].spot_id] * 3)
        self.assertEqual(matched[3].spot_id, spots[1].spot_id)
        self.assertEqual(medoids[spots[0].spot_id], "item-1")

    def test_internal_network_respects_true_entries_and_does_not_bridge_gaps(self) -> None:
        observations = [
            SpotObservation(
                observation_id=f"{run}:{generation}", run_dir=run,
                run_id=None, run_index=run_index, sequence_index=generation,
                iteration=generation, evaluation_count=generation + 1,
                state=[[float(generation)]],
                metadata={"population": [[float(generation)]]},
            )
            for run_index, run in enumerate(("run-a", "run-b"))
            for generation in range(3)
        ]
        member_indexes = [0, 2, 4, 5]
        self.assertEqual(internal_entry_indexes(observations, member_indexes), [0, 2, 4])
        spot_ids = ("spot-000001", "spot-000002")
        matched = [
            MatchedSpotObservation(observations[index], spot_ids[0 if index == 0 else 1])
            for index in member_indexes
        ]
        spots = [
            SpotDefinition(
                spot_id=spot_id, representative_state=[[float(number)]],
                canonical_key=str(number), observation_count=1,
                objective_values=[],
            )
            for number, spot_id in enumerate(spot_ids)
        ]
        network = internal_spot_network(observations, matched, spots)
        self.assertEqual(network["edges"], [])
        self.assertEqual(network["nodes"][0]["boundary_entries"], 1)
        self.assertEqual(network["nodes"][1]["boundary_entries"], 2)
        self.assertEqual(network["nodes"][1]["w_merged"], 1)
        self.assertEqual(network["nodes"][1]["w_stop"], 2)

    def test_global_flat_index_retains_both_threshold_variants(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            study = Path(directory)
            experiment = study / "setting" / "algorithm"
            analysis = experiment / "analysis"
            analysis.mkdir(parents=True)
            (analysis / "obn_flat.json").write_text(json.dumps({
                "artifacts": [
                    {"flavor": "population_genome", "flavor_label": "Population · genome",
                     "distance": "symmetric_chamfer", "threshold_rule": rule,
                     "html": f"obn_flat/population_genome__symmetric_chamfer__{rule}.html"}
                    for rule in ("show_all_init", "estimate_init")
                ]
            }), encoding="utf-8")
            analyzer = GlobalFlatStudyAnalyzer(
                experiment_groups={"setting": {"algorithm": "setting/algorithm"}}
            )
            analyzer.analyze_study(study, [experiment])
            summary = json.loads((study / "analysis" / "obn_flat_global.json").read_text())
            views = summary["settings"]["setting"]["algorithms"]["algorithm"]["views"]
            self.assertEqual(set(views), {
                "population_genome__symmetric_chamfer__show_all_init",
                "population_genome__symmetric_chamfer__estimate_init",
            })
            rendered = (study / "analysis" / "obn_flat_global.html").read_text()
            self.assertIn('id="threshold-rule"', rendered)

    def test_full_matrix_artifacts_reuse_distances_and_render_internal_views(self) -> None:
        problem = IdentityObjectives(
            name="identity", dimension=2, lower_bound=0.0, upper_bound=1.0,
            objective_count=2, objectives_minimize=[True, True],
        )
        problem.metadata.update({"objective_lower_bounds": [0.0, 0.0], "objective_upper_bounds": [1.0, 1.0]})
        experiment = OptimizationExperiment(name="full_matrix", target_runs=2, problem=problem)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = (
                [[0.1, 0.1], [0.2, 0.2], [0.9, 0.9]],
                [[0.8, 0.8], [0.81, 0.81], [0.1, 0.1]],
            )
            for index, points in enumerate(runs):
                run_dir = root / f"run-{index}"
                run_dir.mkdir()
                (run_dir / "status.json").write_text(json.dumps({
                    "status": "complete", "run_id": str(index), "run_index": index,
                }), encoding="utf-8")
                (run_dir / "trace.jsonl").write_text(
                    "".join(json.dumps({
                        "iteration": generation, "evaluation_count": generation + 1,
                        "current_solutions": [point],
                    }) + "\n" for generation, point in enumerate(points)), encoding="utf-8",
                )
            analyzer = OBNGraphArtifactsAnalyzer(
                method_name="multi_objective_whole_population_genome/earths_mover_continuous",
                distance_specs=CHAMFER_ONLY, flavors=GRAPH_FLAVORS,
                merging_rule="full_matrix",
            )
            with patch(
                "src.analyzers.obn_matrix.population_distance_between_observations",
                wraps=population_distance_between_observations,
            ) as distances:
                analyzer.analyze_experiment(experiment, root)
                self.assertGreater(distances.call_count, 0)
                distances.reset_mock()
                analyzer.analyze_experiment(experiment, root)
                self.assertEqual(distances.call_count, 0)
            analysis = root / "analysis"
            self.assertEqual(len(list((analysis / "obn_distances").glob("*.npy"))), 4)
            self.assertEqual(len(list((analysis / "obn_graphs").glob("*.json"))), 9)
            self.assertEqual(len(list((analysis / "obn_internal").glob("*.json"))), 16)
            with patch(
                "src.analyzers.obn_fancy.population_distance_value",
                side_effect=AssertionError("flat MDS recomputed a saved pair"),
            ):
                OBNFlatAnalyzer(include_graph_metrics=False).analyze_experiment(experiment, root)
            index = json.loads((analysis / "obn_flat.json").read_text(encoding="utf-8"))
            self.assertEqual(len(index["artifacts"]), 9)
            self.assertEqual(len(index["comparisons"]), 2)
            self.assertEqual(len(index["internal_views"]), 16)
            parent = json.loads((analysis / "obn_graphs" / "population_genome__symmetric_chamfer__show_all_init.json").read_text())
            self.assertEqual(parent["merging_rule"], "full_matrix")
            self.assertEqual(parent["method_configuration"]["matcher"]["population_distance"], "symmetric_chamfer")
            self.assertEqual(len(parent["observation_spots"]), 6)
            self.assertEqual(len(parent["internal_views"]), 2)
            for item in parent["internal_views"]:
                internal = json.loads((analysis / item["path"]).read_text())
                calibration = internal["threshold_calibration"]
                self.assertLessEqual(calibration["value"], parent["threshold"] / 2)
                self.assertGreaterEqual(calibration["raw_value"], calibration["value"])
                self.assertEqual(calibration["refinement_cap"], parent["threshold"] / 2)
                self.assertEqual(calibration["parent_threshold"], parent["threshold"])
            flat = (analysis / "obn_flat" / "population_genome__symmetric_chamfer__show_all_init.html").read_text()
            self.assertIn('id="threshold-choice"', flat)
            self.assertIn('id="drilldown-dialog"', flat)
            self.assertIn("Spots are connected components", flat)
            self.assertIn("internal_parent_spot", json.dumps(parent))


if __name__ == "__main__":
    unittest.main()
