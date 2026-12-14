import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.analysis_extension import load_extension
from src.analyzers import CandidateCooccurrenceAnalyzer, GlobalCandidateCooccurrenceStudyAnalyzer
from src.analyzers.candidate_cooccurrence import candidate_mds, cooccurrence_data, global_dominance_counts
from src.experiment import OptimizationExperiment
from src.problems import BinaryOneMaxProblem


def make_run(root, name, steps):
    run = root / name
    run.mkdir(parents=True)
    (run / "status.json").write_text(json.dumps({"status": "complete"}))
    (run / "trace.jsonl").write_text("".join(json.dumps({
        "iteration": iteration, "current_solutions": rows,
    }) + "\n" for iteration, rows in steps))
    return run


class CandidateCooccurrenceTests(unittest.TestCase):
    def test_multiset_counts_and_edges_are_specific_to_actual_generation(self):
        a, b, c, d = [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = [make_run(root, "run-a", [(0, [a, a, b]), (5, [d, d, b]), (9, [d, d, d])]),
                    make_run(root, "run-b", [(0, [a, b, c])])]
            data = cooccurrence_data(BinaryOneMaxProblem(dimension=3), runs)
        ids = {tuple(n["encoding"]): n["id"] for n in data["nodes"]}
        ai, bi, ci, di = [ids[tuple(x)] for x in (a, b, c, d)]
        first, middle, last = data["generations"]
        self.assertEqual([f["iteration"] for f in data["generations"]], [0, 5, 9])
        self.assertEqual(first["nodes"], [[ai, 3, 2], [bi, 2, 2], [ci, 1, 1]])
        self.assertEqual(first["edges"], [[ai, bi, 2], [ai, ci, 1], [bi, ci, 1]])
        self.assertEqual(middle["edges"], [[bi, di, 1]])
        self.assertEqual(middle["runs"], ["run-a"])
        self.assertEqual(last["nodes"], [[di, 3, 1]])
        self.assertEqual(last["edges"], [])
        self.assertEqual(len(data["nodes"]), 4)
        archive = data["all_time"]
        self.assertEqual(archive["runs"], ["run-a", "run-b"])
        self.assertEqual(archive["run_candidates"], [[ai, bi, di], [ai, bi, ci]])
        self.assertEqual(archive["nodes"], [[ai, 3, 2], [bi, 3, 2], [di, 5, 1], [ci, 1, 1]])
        # a and d never coexist at a generation, but share run-a's archive.
        weights = {}
        from itertools import combinations
        for members in archive["run_candidates"]:
            for pair in combinations(members, 2):
                weights[pair] = weights.get(pair, 0) + 1
        self.assertEqual(weights[ai, di], 1)
        self.assertEqual(weights[ai, bi], 2)
        self.assertNotIn(tuple(sorted((ci, di))), weights)
        self.assertTrue(all(n["fitness"] == sum(n["encoding"]) for n in data["nodes"]))
        progression = data["fitness_progression"]
        self.assertEqual(progression["source"], "recorded_current_populations")
        self.assertEqual([run["id"] for run in progression["runs"]], ["run-a", "run-b"])
        self.assertEqual(progression["runs"][0]["steps"],
                         [[0, None, [0.0, 0.0, 1.0]], [5, None, [3.0, 3.0, 1.0]], [9, None, [3.0, 3.0, 3.0]]])
        self.assertEqual(progression["runs"][1]["steps"], [[0, None, [0.0, 1.0, 1.0]]])

    def test_mds_is_individual_distance_and_deterministic(self):
        problem = BinaryOneMaxProblem(dimension=3)
        candidates = np.asarray([[0, 0, 0], [1, 1, 1]])
        coordinates, metadata = candidate_mds(candidates, problem)
        self.assertAlmostEqual(float(np.linalg.norm(coordinates[0] - coordinates[1])), 1)
        self.assertEqual(metadata["method"], "classical_mds")
        more = np.asarray([[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 1, 1]])
        first, metadata = candidate_mds(more, problem, max_landmarks=2)
        second, _ = candidate_mds(more, problem, max_landmarks=2)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all(np.isfinite(first)))
        self.assertEqual(metadata["method"], "landmark_classical_mds")
        self.assertEqual(metadata["landmark_count"], 2)

    def test_exact_tooltip_fitness_and_optimization_direction(self):
        class FractionalFitness(BinaryOneMaxProblem):
            def evaluate(self, candidate):
                return float(np.pi + sum(candidate) / 7)
        with tempfile.TemporaryDirectory() as directory:
            run = make_run(Path(directory), "run-a", [(3, [[0, 0], [1, 0]])])
            for minimize in (True, False):
                problem = FractionalFitness(dimension=2, minimize=minimize)
                data = cooccurrence_data(problem, [run], fitness_scale={"lower_bounds": [0], "upper_bounds": [10]})
                self.assertEqual(data["minimize"], minimize)
                self.assertEqual(data["fitness_scale"]["source"], "shared_study_bounds")
                for node in data["nodes"]:
                    self.assertEqual(node["fitness_text"], repr(problem.evaluate(node["encoding"])))
                    self.assertEqual(json.loads(node["encoding_text"]), node["encoding"])

    def test_global_dominance_matches_brute_force_with_ties_and_mixed_directions(self):
        rng = np.random.default_rng(42)
        for objectives in (2, 3):
            values = rng.integers(-3, 4, size=(100, objectives)).astype(float)
            weights = rng.integers(1, 10, size=100)
            for directions in ([True] * objectives, [False] * objectives, [True] + [False] * (objectives - 1)):
                signed = values * np.where(directions, 1, -1)
                expected = [sum(int(w) for other, w in zip(signed, weights)
                                if np.all(other <= target) and np.any(other < target)) for target in signed]
                np.testing.assert_array_equal(global_dominance_counts(values, weights, directions), expected)

    def test_multiobjective_colours_count_all_generations_runs_and_duplicate_occurrences(self):
        class MixedObjectives(BinaryOneMaxProblem):
            objective_count = 2
            objectives_minimize = [True, False]

            def evaluate(self, candidate):
                # x1 is deliberately neutral, creating tied objective vectors
                # from different encodings. x0=0 dominates x0=1.
                return [float(candidate[0]), float(1 - candidate[0])]

        a, tied, dominated = [0, 0], [0, 1], [1, 0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = [make_run(root, "run-a", [(0, [dominated, dominated]), (5, [a, a])]),
                    make_run(root, "run-b", [(0, [tied, dominated]), (9, [a, dominated])])]
            data = cooccurrence_data(MixedObjectives(dimension=2), runs)
        by_encoding = {tuple(node["encoding"]): node for node in data["nodes"]}
        self.assertEqual(data["colour_mode"], "global_dominance_count")
        self.assertEqual(data["objectives_minimize"], [True, False])
        self.assertEqual(data["dominance_scale"]["total_individual_occurrences"], 8)
        self.assertEqual(data["dominance_scale"]["upper"], 4)
        self.assertEqual(by_encoding[tuple(a)]["dominance_count"], 0)
        self.assertEqual(by_encoding[tuple(tied)]["dominance_count"], 0)
        self.assertEqual(by_encoding[tuple(dominated)]["dominance_count"], 4)
        for node in data["nodes"]:
            self.assertEqual(json.loads(node["fitness_text"]), node["fitness"])

    def test_all_nondominated_candidates_keep_zero_anchored_colour_scale(self):
        class Tradeoff(BinaryOneMaxProblem):
            objective_count = 2
            objectives_minimize = [True, True]

            def evaluate(self, candidate):
                return [sum(candidate), -sum(candidate)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = make_run(root, "run-a", [(0, [[0, 0], [1, 0], [1, 1]])])
            data = cooccurrence_data(Tradeoff(dimension=2), [run])
            self.assertEqual(data["dominance_scale"]["upper"], 0)
            self.assertTrue(all(node["dominance_count"] == 0 for node in data["nodes"]))
            experiment = OptimizationExperiment(name="tradeoff", target_runs=1, problem=Tradeoff(dimension=2))
            CandidateCooccurrenceAnalyzer().analyze_experiment(experiment, root)
            html = (root / "analysis/candidate_cooccurrence.html").read_text()
            self.assertIn('global dominating individuals: ${node.dominance_count}', html)
            self.assertIn('dominanceMax>0?1-node.dominance_count/dominanceMax:1', html)

    def test_empty_single_candidate_and_duplicate_generations(self):
        problem = BinaryOneMaxProblem(dimension=2)
        self.assertEqual(cooccurrence_data(problem, [])["status"], "skipped")
        with tempfile.TemporaryDirectory() as directory:
            run = make_run(Path(directory), "run-a", [(4, [[1, 1], [1, 1]])])
            data = cooccurrence_data(problem, [run])
            self.assertEqual(data["nodes"][0]["x"], 0)
            self.assertEqual(data["nodes"][0]["y"], 0)
            self.assertEqual(data["generations"][0]["edges"], [])
            (run / "trace.jsonl").write_text((run / "trace.jsonl").read_text() * 2)
            with self.assertRaisesRegex(ValueError, "More than one population"):
                cooccurrence_data(problem, [run])

    def test_html_and_global_selector_use_only_saved_completed_populations(self):
        with tempfile.TemporaryDirectory() as directory:
            study = Path(directory)
            experiment_dir = study / "setting" / "ga"
            make_run(experiment_dir, "run-a", [(0, [[0, 0], [1, 0]]), (7, [[1, 0], [1, 1]])])
            experiment = OptimizationExperiment(name="test <title>", target_runs=1,
                                                problem=BinaryOneMaxProblem(dimension=2))
            analyzer = CandidateCooccurrenceAnalyzer()
            analyzer.analyze_experiment(experiment, experiment_dir)
            html = (experiment_dir / "analysis/candidate_cooccurrence.html").read_text()
            self.assertIn("test &lt;title&gt;", html)
            self.assertIn('state={frame:frames.length-1', html)
            self.assertIn('connected.add(b)', html)
            self.assertIn('node.encoding_text', html)
            self.assertIn('node.fitness_text', html)
            self.assertIn('id="dot-size"', html)
            self.assertIn('id="generation"', html)
            self.assertIn('id="time-scope"', html)
            self.assertIn('id="fitness-open"', html)
            self.assertIn('id="fitness-dialog"', html)
            self.assertIn('id="fitness-run"', html)
            self.assertIn('id="fitness-tooltip"', html)
            self.assertIn('All time · run archives', html)
            global_analyzer = GlobalCandidateCooccurrenceStudyAnalyzer(
                experiment_groups={"setting": {"ga": "setting/ga", "missing": "setting/missing"}},
                setting_labels={"setting": "Example setting"}, algorithm_labels={"ga": "GA"},
            )
            global_analyzer.analyze_study(study, [experiment_dir])
            data = json.loads((study / "analysis/candidate_cooccurrence_global.json").read_text())
            self.assertEqual(data["status"], "partial")
            self.assertEqual(data["missing_experiments"], ["setting/missing"])
            self.assertEqual(data["settings"]["setting"]["algorithms"]["ga"]["url"],
                             "../setting/ga/analysis/candidate_cooccurrence.html")


    def test_multiobjective_backfill_is_analysis_only(self):
        plan = load_extension(Path(__file__).parents[1] / "exp/emo_study_adv2_2/re_setup_candidate_cooccurrence.py")
        self.assertFalse(plan.setup_analyzers)
        self.assertFalse(plan.run_analyzers)
        self.assertEqual(len(plan.experiment_analyzers), 1)
        groups = plan.study_analyzers[0].experiment_groups
        self.assertEqual(len(groups), 126)
        self.assertEqual(sum(len(group) for group in groups.values()), 378)


if __name__ == "__main__":
    unittest.main()
