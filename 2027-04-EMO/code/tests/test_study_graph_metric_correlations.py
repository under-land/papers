from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from src.analyzers.study_level import (
    AlgorithmGraphMetricCorrelationAnalyzer,
    GRAPH_METRIC_DESCRIPTIONS,
    GlobalFancyStudyAnalyzer,
    GlobalFlatStudyAnalyzer,
    correlation_values,
    graph_metric_performance_correlations,
    load_archive_hypervolumes,
    pearson,
    render_graph_metric_correlation_html,
    render_correlation_artifact_selector,
)


class StudyGraphMetricCorrelationTests(unittest.TestCase):
    def test_global_fancy_study_analyzer_indexes_flavors_and_distances(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            study_dir = Path(temporary_directory)
            experiment_dir = study_dir / "uf5" / "a_cmaes"
            analysis_dir = experiment_dir / "analysis"
            analysis_dir.mkdir(parents=True)
            (analysis_dir / "obn_fancy.json").write_text(json.dumps({
                "artifacts": [
                    {
                        "flavor": "population_genome",
                        "flavor_label": "Population · genome",
                        "distance": "earth_mover",
                        "label": "Population · genome · Earth mover",
                        "html": "obn_fancy/population_genome__earth_mover.html",
                    },
                    {
                        "flavor": "archive_objective",
                        "flavor_label": "Archive · objective",
                        "distance": "sinkhorn",
                        "label": "Archive · objective · Sinkhorn",
                        "html": "obn_fancy/archive_objective__sinkhorn.html",
                    },
                ]
            }))
            analyzer = GlobalFancyStudyAnalyzer(
                experiment_groups={"uf5": {"a_cmaes": "uf5/a_cmaes"}},
                algorithm_labels={"a_cmaes": "A-CMA-ES"},
            )

            analyzer.analyze_study(study_dir, [experiment_dir])

            rendered = (study_dir / "analysis" / "obn_fancy_global.html").read_text()
            summary = json.loads(
                (study_dir / "analysis" / "obn_fancy_global.json").read_text()
            )
            self.assertEqual(summary["status"], "complete")
            self.assertIn('id="flavor"', rendered)
            self.assertIn('id="distance"', rendered)
            self.assertIn("archive_objective__sinkhorn", rendered)
            self.assertIn('flavor.value="population_genome"', rendered)
            self.assertIn('available.sinkhorn?"sinkhorn"', rendered)
            self.assertIn(
                "../uf5/a_cmaes/analysis/obn_fancy/archive_objective__sinkhorn.html",
                rendered,
            )

    def test_global_flat_study_analyzer_indexes_available_experiments(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            study_dir = Path(temporary_directory)
            experiments = [
                study_dir / setting / algorithm
                for setting in ("f01", "f02")
                for algorithm in ("nsga2", "moead")
            ]
            for experiment_dir in experiments[:3]:
                analysis_dir = experiment_dir / "analysis"
                analysis_dir.mkdir(parents=True)
                (analysis_dir / "obn_flat.json").write_text(json.dumps({
                    "schema": "alice.obn_flat_index.v1",
                    "status": "complete",
                    "artifacts": [
                        {
                            "flavor": "population_genome",
                            "flavor_label": "Population · genome",
                            "distance": "sinkhorn",
                            "label": "Population · genome · Sinkhorn",
                            "html": "obn_flat/population_genome__sinkhorn.html",
                        },
                        {
                            "flavor": "stn_moo",
                            "flavor_label": "MOO-STN",
                            "distance": "decomposition",
                            "label": "MOO-STN · decomposition",
                            "html": "obn_flat/stn_moo__decomposition.html",
                        },
                    ],
                }))
            analyzer = GlobalFlatStudyAnalyzer(
                experiment_groups={
                    setting: {algorithm: f"{setting}/{algorithm}"
                              for algorithm in ("nsga2", "moead")}
                    for setting in ("f01", "f02")
                },
                setting_labels={"f01": "Function 1", "f02": "Function 2"},
            )

            analyzer.analyze_study(study_dir, experiments)

            rendered = (study_dir / "analysis" / "obn_flat_global.html").read_text()
            summary = json.loads(
                (study_dir / "analysis" / "obn_flat_global.json").read_text()
            )
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["missing_experiments"], ["f02/moead"])
            self.assertEqual(list(summary["settings"]), ["f01", "f02"])
            self.assertEqual(list(summary["settings"]["f02"]["algorithms"]), ["nsga2"])
            self.assertEqual(analyzer.to_json()["index_filename"], "obn_flat.json")
            self.assertIn('id="setting"', rendered)
            self.assertIn('id="algorithm"', rendered)
            self.assertIn('id="flavor"', rendered)
            self.assertIn('id="distance"', rendered)
            self.assertIn('alice.obn_flat.restore_font_scale', rendered)
            self.assertIn('title="Flat OBN visualization"', rendered)
            self.assertIn("stn_moo__decomposition", rendered)
            self.assertIn(
                "../f01/nsga2/analysis/obn_flat/population_genome__sinkhorn.html",
                rendered,
            )

    def test_artifact_selector_preserves_correlation_coloring(self) -> None:
        rendered = render_correlation_artifact_selector(
            "Example",
            [("earth_mover.json", "details/earth_mover.html"),
             ("sinkhorn.json", "details/sinkhorn.html")],
        )

        self.assertIn("restoreColorSetting", rendered)
        self.assertIn("alice-correlation-colors-apply", rendered)
        self.assertIn("alice-correlation-colors-state", rendered)
        self.assertIn("alice-correlation-colors-ready", rendered)
        self.assertIn(
            '<option value="details/earth_mover.html" selected>', rendered
        )
        self.assertIn(
            '<iframe id="view" src="details/earth_mover.html"', rendered
        )

    def test_archive_hypervolume_uses_nondominated_front_and_fixed_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            experiment_dir = Path(temporary_directory)
            run_dir = experiment_dir / "run-1"
            run_dir.mkdir()
            (run_dir / "status.json").write_text(json.dumps({"status": "complete"}))
            (run_dir / "result.json").write_text(
                json.dumps(
                    {
                        "metadata": {
                            "archive": [
                                {"objectives": [0.5, 0.5]},
                                {"objectives": [0.8, 0.2]},
                                {"objectives": [0.1, 0.1]},
                            ]
                        }
                    }
                )
            )
            problem = {
                "objective_count": 2,
                "objectives_minimize": [False, False],
                "objective_lower_bounds": [0.0, 0.0],
                "objective_upper_bounds": [1.0, 1.0],
            }

            values = load_archive_hypervolumes(experiment_dir, problem)

        self.assertEqual(len(values), 1)
        self.assertAlmostEqual(values[0], 0.31)

    def test_archive_hypervolume_accepts_study_calibrated_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            experiment_dir = Path(temporary_directory)
            run_dir = experiment_dir / "run-1"
            run_dir.mkdir()
            (run_dir / "status.json").write_text(json.dumps({"status": "complete"}))
            (run_dir / "result.json").write_text(json.dumps({
                "metadata": {"archive": [{"objectives": [0.5, 0.5]}]}
            }))
            problem = {
                "objective_count": 2,
                "objectives_minimize": [True, True],
            }

            values = load_archive_hypervolumes(
                experiment_dir,
                problem,
                objective_bounds=([0.0, 0.0], [1.0, 1.0]),
            )

        self.assertEqual(values, [0.25])

    def test_pearson_ignores_missing_pairs(self) -> None:
        self.assertAlmostEqual(pearson([1, None, 2, 3], [3, 9, 2, 1]), -1.0)

    def test_correlations_use_one_value_per_experiment_graph(self) -> None:
        rows = graph_metric_performance_correlations(
            [
                {"metrics": {"n_nodes": 1, "density": 0.1}, "performance": 2},
                {"metrics": {"n_nodes": 2, "density": 0.2}, "performance": 4},
                {"metrics": {"n_nodes": 3, "density": 0.3}, "performance": 6},
            ]
        )

        by_metric = {row["metric"]: row for row in rows}
        self.assertAlmostEqual(by_metric["n_nodes"]["pearson_correlation"], 1.0)
        self.assertAlmostEqual(by_metric["density"]["pearson_correlation"], 1.0)
        self.assertEqual(by_metric["n_nodes"]["experiments"], 3)

    def test_correlations_standardize_within_configured_problem_groups(self) -> None:
        records = [
            {"experiment": "a1", "metrics": {"metric": 1.0}, "performance": 3.0},
            {"experiment": "a2", "metrics": {"metric": 2.0}, "performance": 2.0},
            {"experiment": "a3", "metrics": {"metric": 3.0}, "performance": 1.0},
            {"experiment": "b1", "metrics": {"metric": 1000.0}, "performance": 10.0},
            {"experiment": "b2", "metrics": {"metric": 2000.0}, "performance": 20.0},
            {"experiment": "b3", "metrics": {"metric": 3000.0}, "performance": 30.0},
        ]
        groups = {"A": ["a1", "a2", "a3"], "B": ["b1", "b2", "b3"]}

        metric_values, performance_values = correlation_values(records, "metric", groups)

        self.assertAlmostEqual(pearson(metric_values, performance_values), 0.0)

    def test_normalization_groups_must_not_overlap(self) -> None:
        records = [
            {"experiment": "a", "metrics": {"metric": 1.0}, "performance": 1.0},
            {"experiment": "b", "metrics": {"metric": 2.0}, "performance": 2.0},
        ]

        with self.assertRaisesRegex(ValueError, "only one normalization group"):
            correlation_values(records, "metric", {"First": ["a"], "Second": ["a", "b"]})

    def test_html_contains_all_algorithm_groups(self) -> None:
        summary = {
            "groups": {
                "CMA-ES": [
                    {"experiment": "p1_cmaes", "problem": "p1", "metrics": {"n_nodes": 10}, "performance": 0.8},
                    {"experiment": "p2_cmaes", "problem": "p2", "metrics": {"n_nodes": 20}, "performance": 0.9},
                ],
                "EA / MOEA": [
                    {"experiment": "p1_ea", "problem": "p1", "metrics": {"n_nodes": 12}, "performance": 0.7},
                    {"experiment": "p2_ea", "problem": "p2", "metrics": {"n_nodes": 22}, "performance": 0.75},
                ],
            },
            "correlations": {
                "CMA-ES": [{"metric": "n_nodes", "pearson_correlation": 0.5, "experiments": 2}],
                "EA / MOEA": [{"metric": "n_nodes", "pearson_correlation": -0.5, "experiments": 2}],
            },
        }

        rendered = render_graph_metric_correlation_html("Example", summary)

        self.assertIn("CMA-ES", rendered)
        self.assertIn("EA / MOEA", rendered)
        self.assertIn("Pearson r (graphs)", rendered)
        self.assertIn("(n=2)", rendered)
        self.assertIn('id="correlation-color-toggle"', rendered)
        self.assertIn("Color all correlations", rendered)
        self.assertIn("corr-pos-medium", rendered)
        self.assertIn("corr-neg-medium", rendered)
        self.assertIn('classList.toggle("color-correlations"', rendered)
        self.assertIn("alice-correlation-colors-state", rendered)
        self.assertIn("alice-correlation-colors-ready", rendered)
        self.assertIn("alice-correlation-colors-apply", rendered)
        self.assertIn('data-description="Number of distinct spots', rendered)
        self.assertIn("metric-name:hover::after", rendered)
        self.assertIn('data-dialog-id="metric-dialog-0-0"', rendered)
        self.assertIn('<dialog class="metric-dialog"', rendered)
        self.assertIn("Correlation is calculated across the listed problems", rendered)
        self.assertIn("Raw metric", rendered)
        self.assertIn("Performance", rendered)
        self.assertIn("p1", rendered)
        self.assertIn(">10<", rendered)
        self.assertIn("showModal()", rendered)

    def test_problem_groups_split_records_before_algorithm_groups(self) -> None:
        analyzer = AlgorithmGraphMetricCorrelationAnalyzer(
            algorithm_groups={"Algorithm": ["bbob_a", "rho_a"]},
            problem_groups={"Combined": ["bbob_a", "rho_a"], "BBOB": ["bbob_a"]},
        )
        records = [
            {"experiment": "bbob_a", "algorithm": "a"},
            {"experiment": "rho_a", "algorithm": "a"},
        ]

        split = analyzer.problem_group_records(records)

        self.assertEqual([item["experiment"] for item in split["Combined"]], ["bbob_a", "rho_a"])
        self.assertEqual([item["experiment"] for item in split["BBOB"]], ["bbob_a"])

    def test_html_explains_performance_direction_and_problem_groups(self) -> None:
        summary = {
            "analyses": {
                "BBOB": {
                    "groups": {"CMA-ES": [{}, {}]},
                    "correlations": {
                        "CMA-ES": [
                            {"metric": "n_nodes", "pearson_correlation": 0.5, "experiments": 2}
                        ]
                    },
                }
            }
        }

        rendered = render_graph_metric_correlation_html("Example", summary)

        self.assertIn("For minimization, the objective value is sign-inverted", rendered)
        self.assertIn("closer to the global optimum", rendered)
        self.assertIn("A positive correlation means", rendered)
        self.assertIn("z-standardized", rendered)
        self.assertIn("<h2>BBOB</h2>", rendered)
        self.assertIn("<th>CMA-ES<br>", rendered)

    def test_problem_group_description_opens_domain_dialog(self) -> None:
        summary = {
            "analyses": {
                "CEC 2009 UF5": {
                    "groups": {"Algorithm": [{}, {}]},
                    "correlations": {
                        "Algorithm": [
                            {"metric": "n_nodes", "pearson_correlation": 0.5, "experiments": 2}
                        ]
                    },
                }
            },
            "problem_group_descriptions": {
                "CEC 2009 UF5": {
                    "artifact": "cec2009_uf.md",
                    "short": "Alice maps the unit cube to the canonical domain.",
                    "markdown": "# Domain\n\nSee [jMetalPy](https://github.com/jMetal/jMetalPy).",
                }
            },
        }

        rendered = render_graph_metric_correlation_html("Example", summary)

        self.assertIn("Alice maps the unit cube", rendered)
        self.assertIn('id="problem-dialog-0"', rendered)
        self.assertIn("https://github.com/jMetal/jMetalPy", rendered)
        self.assertIn("../problem_descriptions/cec2009_uf.md", rendered)

    def test_every_reported_graph_metric_has_a_tooltip(self) -> None:
        expected = {
            "n_nodes", "n_best", "n_sinks", "n_edges", "density", "avg_deg",
            "max_in_deg", "max_out_deg", "n_components", "prop_reach_best",
            "count_best", "avg_path_best", "avg_in_deg_best", "avg_fit_dev",
            "n_sources", "prop_improving", "prop_worsening", "prop_equal",
            "best_basin_weight", "avg_basin_weight",
        }

        self.assertEqual(set(GRAPH_METRIC_DESCRIPTIONS), expected)


if __name__ == "__main__":
    unittest.main()
