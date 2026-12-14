from src.analyzers import (
    AlgorithmGraphMetricCorrelationAnalyzer,
    FancyFitnessScaleStudyAnalyzer,
    GlobalFancyStudyAnalyzer,
)
from src.study import Study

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


def setup() -> Study:
    rho_names = [name for name, *_ in RHO_MNK_PROBLEMS]
    bbob_names = [name for name, *_ in BBOB_PAIR_PROBLEMS]
    uf_names = [name for name, *_ in UF_PROBLEMS]
    problem_names = [*rho_names, *DBMOPP_INSTANCES, *bbob_names, *uf_names]
    experiments_by_algorithm = {
        label: [f"{name}/{suffix}" for name in problem_names]
        for suffix, label in ALGORITHM_LABELS.items()
    }
    experiments = [
        experiment
        for algorithm_experiments in experiments_by_algorithm.values()
        for experiment in algorithm_experiments
    ]
    problem_labels = {
        f"{name}/{algorithm}": name
        for name in problem_names
        for algorithm in ALL_ALGORITHMS
    }
    experiment_groups = {
        name: {algorithm: f"{name}/{algorithm}" for algorithm in ALL_ALGORITHMS}
        for name in problem_names
    }
    family_groups = {
        "Rho-MNK": [
            f"{name}/{algorithm}" for name in rho_names for algorithm in ALL_ALGORITHMS
        ],
        "DBMOPP": [
            f"{name}/{algorithm}"
            for name in DBMOPP_INSTANCES
            for algorithm in ALL_ALGORITHMS
        ],
        "BBOB pairs": [
            f"{name}/{algorithm}"
            for name in bbob_names
            for algorithm in ALL_ALGORITHMS
        ],
        "CEC 2009 UF": [
            f"{name}/{algorithm}" for name in uf_names for algorithm in ALL_ALGORITHMS
        ],
    }
    setting_labels = {
        name: name.replace("_", " ").upper() if name.startswith("uf") else name
        for name in problem_names
    }
    return Study(
        name="emo_study_adv2",
        analyzers=[
            FancyFitnessScaleStudyAnalyzer(experiment_groups=experiment_groups),
            AlgorithmGraphMetricCorrelationAnalyzer(
                title=(
                    "Three multi-objective optimizers across extended rho-MNK, "
                    "DBMOPP, BBOB-pair, and CEC 2009 UF designs"
                ),
                algorithm_groups=experiments_by_algorithm,
                problem_groups={"Combined": experiments, **family_groups},
                normalization_groups=family_groups,
                problem_labels=problem_labels,
                performance_measure="pareto_front_hypervolume",
            ),
            GlobalFancyStudyAnalyzer(
                title="EMO study advanced 2: global fancy OBN explorer",
                experiment_groups=experiment_groups,
                setting_labels=setting_labels,
                algorithm_labels=ALGORITHM_LABELS,
            ),
        ],
    )
