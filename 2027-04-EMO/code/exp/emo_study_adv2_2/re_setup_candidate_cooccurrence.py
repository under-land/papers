"""Add global-dominance candidate views without rerunning any optimizers."""

from exp.emo_study_adv2_2.setup import setup as study_setup
from src.analysis_extension import AnalysisExtension
from src.analyzers import CandidateCooccurrenceAnalyzer, GlobalCandidateCooccurrenceStudyAnalyzer


def setup():
    flat = study_setup().analyzers[1]
    return AnalysisExtension(
        name="candidate_cooccurrence",
        experiment_analyzers=[CandidateCooccurrenceAnalyzer()],
        study_analyzers=[GlobalCandidateCooccurrenceStudyAnalyzer(
            experiment_groups=flat.experiment_groups,
            setting_labels=flat.setting_labels,
            algorithm_labels=flat.algorithm_labels,
        )],
    )
