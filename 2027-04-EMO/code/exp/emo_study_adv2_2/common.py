"""Chamfer-only flat-view study over DBMOPP, bi-objective UF, and COCO."""

from __future__ import annotations

from typing import Any

from exp.emo_study_adv2.common import (
    ALL_ALGORITHMS,
    DBMOPP_INSTANCES,
    UF_PROBLEMS,
    configured_optimizer as previous_optimizer,
    configured_problem as previous_problem,
)
from exp.emo_study_adv2_2._coco import (
    BASE_SEED as COCO_BASE_SEED,
    PROBLEM_NAMES as COCO_PROBLEM_NAMES,
    configured_optimizer as coco_optimizer,
    configured_problem as coco_problem,
    function_id_for_name,
)
from src.analyzers import (
    ComputedObjectiveBoundsRunAnalyzer,
    OBNFlatAnalyzer,
    OBNGraphArtifactsAnalyzer,
    WithComputedBounds,
)
from src.experiment import OptimizationExperiment
from src.line import ExperimentLine, InitialPopulationFactory


DEFAULT_THRESHOLD_RULE = "estimate_init"
TARGET_RUNS = 20
POPULATION_SIZE = 20
ITERATIONS = 50
UF_BIOBJECTIVE = tuple(name for name, problem_id, _dimension in UF_PROBLEMS if problem_id <= 7)
PROBLEM_NAMES = (*DBMOPP_INSTANCES, *UF_BIOBJECTIVE, *COCO_PROBLEM_NAMES)
CHAMFER_ONLY = (
    {"id": "symmetric_chamfer", "label": "Symmetric Chamfer", "distance": "symmetric_chamfer"},
)
GRAPH_FLAVORS = (
    "population_genome",
    "archive_genome",
    "population_objective",
    "archive_objective",
    "stn_moo",
)


def configured_problem(name: str) -> tuple[Any, float | None, int]:
    """Return the unchanged benchmark, CMA sigma (if needed), and line seed."""
    if name in DBMOPP_INSTANCES or name in UF_BIOBJECTIVE:
        problem, _continuous, sigma, line_seed = previous_problem(name)
        return problem, sigma, line_seed
    if name in COCO_PROBLEM_NAMES:
        function_id = function_id_for_name(name)
        return coco_problem(function_id), None, COCO_BASE_SEED + function_id * 10
    raise ValueError(f"Unknown advanced flat-study problem: {name}")


def configured_experiment(problem_name: str, algorithm: str) -> OptimizationExperiment:
    if algorithm not in ALL_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    problem, sigma, line_seed = configured_problem(problem_name)
    optimizer = (
        coco_optimizer(algorithm, problem)
        if problem_name in COCO_PROBLEM_NAMES else
        previous_optimizer(algorithm, problem, cmaes_sigma=float(sigma))
    )
    return OptimizationExperiment(
        name=f"{problem_name}_{algorithm}",
        target_runs=TARGET_RUNS,
        base_seed=line_seed + ALL_ALGORITHMS.index(algorithm) + 1,
        problem=problem,
        optimizer=optimizer,
        max_iterations=ITERATIONS,
        run_analyzers=[ComputedObjectiveBoundsRunAnalyzer()],
        experiment_analyzers=[
            OBNGraphArtifactsAnalyzer(
                # This legacy method spec selects normalized-L1 ground geometry;
                # distance_specs replaces its default set distance with Chamfer.
                method_name="multi_objective_whole_population_genome/earths_mover_continuous",
                distance_specs=CHAMFER_ONLY,
                flavors=GRAPH_FLAVORS,
                merging_rule="full_matrix",
            ),
            WithComputedBounds(OBNFlatAnalyzer(include_graph_metrics=False, default_threshold_rule=DEFAULT_THRESHOLD_RULE)),
        ],
        setup_analyzers=[],
    )


def configured_line(problem_name: str) -> ExperimentLine:
    problem, _sigma, line_seed = configured_problem(problem_name)
    return ExperimentLine(
        name=problem_name,
        target_runs=TARGET_RUNS,
        base_seed=line_seed,
        shared_input_factory=InitialPopulationFactory(problem, POPULATION_SIZE),
    )
