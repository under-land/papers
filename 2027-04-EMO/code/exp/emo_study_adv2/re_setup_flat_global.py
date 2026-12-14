"""Add flat OBN views to an already completed emo_study_adv2 call."""

from src.analysis_extension import AnalysisExtension
from src.analyzers import GlobalFlatStudyAnalyzer, OBNFlatAnalyzer, WithComputedBounds

from exp.emo_study_adv2.common import (
    ALL_ALGORITHMS,
    BBOB_PAIR_PROBLEMS,
    DBMOPP_INSTANCES,
    RHO_MNK_PROBLEMS,
    UF_PROBLEMS,
)


ALGORITHM_LABELS = {
    "a_cmaes": "A-CMA-ES",
    "nsga2": "pymoo NSGA-II",
    "moead": "pymoo MOEA/D",
}


def setup() -> AnalysisExtension:
    rho_names = [name for name, *_ in RHO_MNK_PROBLEMS]
    bbob_names = [name for name, *_ in BBOB_PAIR_PROBLEMS]
    uf_names = [name for name, *_ in UF_PROBLEMS]
    problem_names = [*rho_names, *DBMOPP_INSTANCES, *bbob_names, *uf_names]
    return AnalysisExtension(
        name="obn_flat_global",
        experiment_analyzers=[WithComputedBounds(OBNFlatAnalyzer())],
        study_analyzers=[GlobalFlatStudyAnalyzer(
            title="EMO study advanced 2: global flat OBN explorer",
            experiment_groups={
                name: {algorithm: f"{name}/{algorithm}" for algorithm in ALL_ALGORITHMS}
                for name in problem_names
            },
            setting_labels={
                name: name.replace("_", " ").upper() if name.startswith("uf") else name
                for name in problem_names
            },
            algorithm_labels=ALGORITHM_LABELS,
        )],
    )
