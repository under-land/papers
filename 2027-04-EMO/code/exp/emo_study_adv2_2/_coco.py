"""COCO problem and optimiser factories used by the main study."""
from __future__ import annotations
from typing import Any
from src.problems import BBOBBiobjProblem
from src.solvers import ACMAESOptimizer, PymooMOEADOptimizer, PymooNSGAIIOptimizer

SUITE_NAME = "bbob-biobj-ext"


DIMENSION = 10


INSTANCE_ID = 1


FUNCTION_IDS = tuple(range(1, 93))


PROBLEM_NAMES = tuple(f"bbob_biobj_f{function_id:02d}" for function_id in FUNCTION_IDS)


POPULATION_SIZE = 20


CMAES_INITIAL_SIGMA = 35.0


BASE_SEED = 102000


def configured_problem(function_id: int) -> BBOBBiobjProblem:
    if function_id not in FUNCTION_IDS:
        raise ValueError("The study includes COCO bi-objective functions F1--F92.")
    return BBOBBiobjProblem(
        suite_name=SUITE_NAME,
        function_id=function_id,
        instance_id=INSTANCE_ID,
        dimension=DIMENSION,
    )


def function_id_for_name(problem_name: str) -> int:
    if problem_name not in PROBLEM_NAMES:
        raise ValueError(f"Unknown COCO bbob-biobj setting: {problem_name}")
    return int(problem_name.rsplit("f", 1)[1])


def configured_optimizer(algorithm: str, problem: BBOBBiobjProblem) -> Any:
    if algorithm == "a_cmaes":
        return ACMAESOptimizer(
            population_size=POPULATION_SIZE,
            parent_count=10,
            initial_sigma=CMAES_INITIAL_SIGMA,
            max_archive_size=120,
        )
    if algorithm == "nsga2":
        return PymooNSGAIIOptimizer(
            population_size=POPULATION_SIZE,
            offspring_size=POPULATION_SIZE,
            crossover_probability=0.9,
            mutation_probability=1.0 / problem.dimension,
            crossover_eta=15.0,
            mutation_eta=20.0,
        )
    if algorithm == "moead":
        return PymooMOEADOptimizer(
            population_size=POPULATION_SIZE,
            neighborhood_size=10,
            neighborhood_mating_probability=0.9,
            decomposition="auto",
            crossover_probability=0.9,
            mutation_probability=1.0 / problem.dimension,
            mutation_eta=20.0,
            crossover_eta=15.0,
        )
    raise ValueError(f"Unknown algorithm: {algorithm}")

