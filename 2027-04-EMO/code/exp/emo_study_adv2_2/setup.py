"""Study-wide bounds and global flat selector, without fancy or metric reports."""

from exp.emo_study_adv2_2.common import (
    ALL_ALGORITHMS,
    DEFAULT_THRESHOLD_RULE,
    COCO_PROBLEM_NAMES,
    DBMOPP_INSTANCES,
    PROBLEM_NAMES,
    UF_BIOBJECTIVE,
)
from src.analyzers import FancyFitnessScaleStudyAnalyzer, GlobalFlatStudyAnalyzer
from src.study import Study


ALGORITHM_LABELS = {
    "a_cmaes": "A-CMA-ES",
    "nsga2": "pymoo NSGA-II",
    "moead": "pymoo MOEA/D",
}


def setup() -> Study:
    experiment_groups = {
        name: {algorithm: f"{name}/{algorithm}" for algorithm in ALL_ALGORITHMS}
        for name in PROBLEM_NAMES
    }
    setting_labels = {
        **{name: name.replace("_", " ").upper() for name in DBMOPP_INSTANCES},
        **{name: name.replace("_", " ").upper() for name in UF_BIOBJECTIVE},
        **{
            name: f"COCO bbob-biobj F{index}"
            for index, name in enumerate(COCO_PROBLEM_NAMES, start=1)
        },
    }
    return Study(
        name="emo_study_adv2.2",
        analyzers=[
            # Despite its historical name, this analyzer only reduces the
            # run-level objective bounds; it does not create fancy views.
            FancyFitnessScaleStudyAnalyzer(experiment_groups=experiment_groups),
            GlobalFlatStudyAnalyzer(
                title="DBMOPP, bi-objective UF, and COCO: global flat OBN explorer",
                experiment_groups=experiment_groups,
                setting_labels=setting_labels,
                algorithm_labels=ALGORITHM_LABELS,
                default_threshold_rule=DEFAULT_THRESHOLD_RULE,
            ),
        ],
    )
