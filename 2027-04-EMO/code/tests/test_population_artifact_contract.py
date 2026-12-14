"""Population multisets survive detection, full-matrix clustering and rendering."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.analyzers.obn import (
    WholePopulationGenomeSpotDetector, population_from_observation,
    MultiObjectiveWholePopulationGenomeSpotDetector,
    OBNGraphArtifactsAnalyzer, SpotObservation,
)
from src.analyzers.obn_fancy import fancy_network_data_from_artifact
from src.analyzers.obn_flat import OBNFlatAnalyzer
from src.analyzers.obn_matrix import observation_distance_matrix
from src.experiment import OptimizationExperiment
from src.problems import BinaryOneMaxProblem, RandomQUBOProblem
from src.problems.base import MultiObjectiveProblem


class PopulationArtifactContractTests(unittest.TestCase):
    def test_multiobjective_rows_and_objectives_remain_aligned(self):
        class TwoBits(MultiObjectiveProblem):
            def objectives(self, solution):
                return np.asarray([solution[0], solution[1]])
        problem = TwoBits(name="two_bits", dimension=2)
        observation = MultiObjectiveWholePopulationGenomeSpotDetector().detect(
            [{"iteration": 0, "evaluation_count": 3,
              "current_solutions": [[1, 0], [0, 1], [1, 0]]}],
            problem, Path("run-a"), {},
        )[0]
        self.assertEqual(observation.state, [[0, 1], [1, 0], [1, 0]])
        self.assertEqual(observation.metadata["objective_vectors"], observation.state)

    def test_population_state_preserves_duplicate_rows_and_ignores_row_order(self):
        problem = BinaryOneMaxProblem(dimension=3)
        rows = [[1, 0, 0], [0, 1, 0], [1, 0, 0]]
        def detect(values):
            return WholePopulationGenomeSpotDetector().detect(
                [{"iteration": 0, "evaluation_count": 3, "current_solutions": values}],
                problem, Path("run-a"), {},
            )[0]
        first, second = detect(rows), detect(rows[::-1])
        self.assertEqual(first.state, second.state)
        self.assertEqual(np.asarray(first.state).shape, (3, 3))
        self.assertEqual(first.state.count([1, 0, 0]), 2)
        self.assertEqual(first.state, population_from_observation(first))

    def test_scalar_full_matrix_to_flat_has_valid_medoids_and_direction(self):
        for problem in (BinaryOneMaxProblem(dimension=3),
                        BinaryOneMaxProblem(dimension=3, minimize=True),
                        RandomQUBOProblem(dimension=3, seed=5)):
            with self.subTest(problem=problem.name, minimize=problem.minimize), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                populations = [
                    [[0, 0, 0], [1, 0, 0], [1, 0, 0]],
                    [[1, 1, 0], [1, 1, 1], [1, 1, 1]],
                ]
                for run in range(2):
                    run_dir = root / f"run-{run}"
                    run_dir.mkdir()
                    (run_dir / "status.json").write_text(json.dumps({"status": "complete"}))
                    (run_dir / "trace.jsonl").write_text("".join(json.dumps({
                        "iteration": i, "evaluation_count": (i + 1) * 3,
                        "current_solutions": pop,
                    }) + "\n" for i, pop in enumerate(populations)))
                experiment = OptimizationExperiment(target_runs=2, problem=problem)
                OBNGraphArtifactsAnalyzer(
                    flavors=("population_genome", "stn_so"), merging_rule="full_matrix",
                    distance_specs=({"id": "chamfer", "distance": "symmetric_chamfer"},),
                ).analyze_experiment(experiment, root)
                scale = {"lower_bounds": [-10.0], "upper_bounds": [10.0]}
                flat = OBNFlatAnalyzer(fitness_scale=scale, include_graph_metrics=False)
                flat.analyze_experiment(experiment, root)
                for artifact_path in (root / "analysis/obn_graphs").glob("population*.json"):
                    artifact = json.loads(artifact_path.read_text())
                    for spot, population in artifact["representative_sets"].items():
                        self.assertEqual(np.asarray(population).shape, (3, 3))
                        observation_id = artifact["representative_observation_ids"][spot]
                        self.assertEqual(artifact["observation_spots"][observation_id], spot)
                        sequence = int(observation_id.rpartition(":")[2])
                        self.assertEqual(population, sorted(populations[sequence]))
                    view = json.loads((root / "analysis/obn_flat" / artifact_path.name).read_text())
                    for node in view["nodes"]:
                        values = [problem.evaluate(x) for x in node["representative_set"]]
                        expected = 10 - min(values) if problem.minimize else max(values) + 10
                        self.assertTrue(np.isfinite(node["quality"]))
                        self.assertAlmostEqual(node["quality"], expected)
                    broken = {**artifact, "representative_sets": {
                        k: np.asarray(v).reshape(-1).tolist() for k, v in artifact["representative_sets"].items()
                    }}
                    with self.assertRaisesRegex(ValueError, "migrate flattened"):
                        fancy_network_data_from_artifact(problem, broken, scale)

    def test_legacy_flat_matrix_cache_is_reused(self):
        observations = [SpotObservation(
            observation_id=f"run-{i}:000000", run_dir=f"run-{i}", run_id=None,
            run_index=i, sequence_index=0, iteration=0, evaluation_count=2,
            state=[[i, 0], [i, 0]], metadata={"population": [[i, 0], [i, 0]]},
        ) for i in range(2)]
        options = dict(flavor="population_genome", distance_id="chamfer",
                       population_distance="symmetric_chamfer", ground_distance="normalized_hamming",
                       coordinate_range=1.0, sinkhorn_regularization=0.05, sinkhorn_iterations=200)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            matrix, relative = observation_distance_matrix(root, observations, **options)
            original = root / relative
            metadata = json.loads(original.read_text())
            signature = {"configuration": metadata["configuration"], "observations": [
                [o.observation_id, o.iteration, np.asarray(o.state).reshape(-1).tolist()]
                for o in observations
            ]}
            fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            stem = f"population_genome__chamfer__{fingerprint[:16]}"
            legacy = original.with_name(stem + ".json")
            (original.parent / metadata["matrix"]).rename(original.with_name(stem + ".npy"))
            metadata.update(fingerprint=fingerprint, matrix=stem + ".npy")
            legacy.write_text(json.dumps(metadata))
            original.unlink()
            with patch("src.analyzers.obn_matrix.population_distance_between_observations",
                       side_effect=AssertionError("must reuse distances")):
                reused, filename = observation_distance_matrix(root, observations, **options)
            self.assertEqual(filename, legacy.relative_to(root).as_posix())
            self.assertEqual(float(reused[0, 1]), 0.5)


if __name__ == "__main__":
    unittest.main()
