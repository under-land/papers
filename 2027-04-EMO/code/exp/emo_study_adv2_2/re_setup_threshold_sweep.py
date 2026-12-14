"""Add a threshold sensitivity sweep using completed runs and saved distances."""
from exp.emo_study_adv2_2.common import ALL_ALGORITHMS, CHAMFER_ONLY
from exp.emo_study_adv2_2.setup import ALGORITHM_LABELS
from src.analysis_extension import AnalysisExtension
from src.analyzers import GlobalFlatStudyAnalyzer, OBNFlatAnalyzer, OBNGraphArtifactsAnalyzer, WithComputedBounds

PROBLEMS = ("bbob_biobj_f01", "bbob_biobj_f35", "bbob_biobj_f85", "uf5_d30", "dbmopp_l0_d1")
FACTORS = (.25, .5, .75, 1.25, 1.5, 1.75, 2., 3., 4., 5.)
FLAVORS = ("population_genome", "population_objective", "archive_genome", "archive_objective")


class SelectedGraphs(OBNGraphArtifactsAnalyzer):
    def analyze_experiment(self, experiment, experiment_dir):
        if experiment_dir.parent.name in PROBLEMS and experiment_dir.name in ALL_ALGORITHMS:
            super().analyze_experiment(experiment, experiment_dir)


class SelectedViews(OBNFlatAnalyzer):
    def analyze_experiment(self, experiment, experiment_dir):
        if experiment_dir.parent.name in PROBLEMS and experiment_dir.name in ALL_ALGORITHMS:
            super().analyze_experiment(experiment, experiment_dir)


def setup():
    return AnalysisExtension(
        name="obn_threshold_sweep",
        experiment_analyzers=[
            SelectedGraphs(
                method_name="multi_objective_whole_population_genome/earths_mover_continuous",
                distance_specs=CHAMFER_ONLY, flavors=FLAVORS, merging_rule="full_matrix",
                threshold_multipliers=FACTORS, require_saved_distances=True,
                artifact_directory="obn_threshold_sweep_graphs",
                internal_artifact_directory="obn_threshold_sweep_internal",
                summary_filename="obn_threshold_sweep_graphs.json",
            ),
            WithComputedBounds(SelectedViews(
                artifact_directory="obn_threshold_sweep_graphs", view_directory="obn_threshold_sweep",
                html_filename="obn_threshold_sweep.html", data_filename="obn_threshold_sweep.json",
                include_graph_metrics=False, compact_json=True, reuse_fitness_history=True,
                fitness_history_filename="obn_threshold_sweep_fitness.html",
                default_threshold_rule="estimate_init",
            )),
        ],
        study_analyzers=[GlobalFlatStudyAnalyzer(
            title="OBN threshold sensitivity explorer", rebuild_fitness_history=False,
            output_filename="obn_threshold_sweep_global.html",
            summary_filename="obn_threshold_sweep_global.json",
            index_filename="obn_threshold_sweep.json",
            default_threshold_rule="estimate_init",
            experiment_groups={problem: {algorithm: f"{problem}/{algorithm}" for algorithm in ALL_ALGORITHMS}
                               for problem in PROBLEMS},
            algorithm_labels=ALGORITHM_LABELS,
        )],
    )
