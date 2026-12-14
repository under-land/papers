from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.analyzers import (
    ComputedObjectiveBoundsRunAnalyzer,
    OBNGraphMetricsAnalyzer,
    OBNFancyAnalyzer,
    FancyLineAnalyzer,
    WithComputedBounds,
)
from src.experiment import OptimizationExperiment
from src.line import ExperimentLine, InitialPopulationFactory
from src.problems import (
    BBOBPairProblem,
    CEC2009UFProblem,
    DBMOPPProblem,
    RhoMNKLandscapeProblem,
)
from src.solvers import (
    ACMAESOptimizer,
    PymooMOEADOptimizer,
    PymooNSGAIIOptimizer,
)


# Independent optimizer repetitions for each problem/algorithm pair.
TARGET_RUNS = 20
# Number of binary decision variables in the rho-MNK family; DBMOPP stores
# its own ten-dimensional design-space size in each generated artifact.
DIMENSION = 18
# Shared population size for all three optimizers.
POPULATION_SIZE = 20
# Number of recorded iterations; population algorithms use 1,000 evaluations/run.
ITERATIONS = 50
# Directory suffixes are stable algorithm identifiers. The same three
# population-based methods are run on every problem family.
ALL_ALGORITHMS = ("a_cmaes", "nsga2", "moead")
RHO_MNK_ALGORITHMS = ALL_ALGORITHMS
CONTINUOUS_ALGORITHMS = ALL_ALGORITHMS

# CEC 2009 defines ten deterministic UF functions rather than numbered
# instances. Crossing UF1--UF10 with dimensions 10 and 30 yields the requested
# twenty reproducible settings while retaining the suite's canonical domains.
UF_PROBLEMS = tuple(
    (f"uf{problem_id}_d{dimension}", problem_id, dimension)
    for dimension in (10, 30)
    for problem_id in range(1, 11)
)

# DBMOPP names encode local Pareto-set regions (l=0..9) and dominance-
# resistance regions (d=0..1): ten by two gives twenty matched instances.
DBMOPP_INSTANCES = tuple(
    f"dbmopp_l{local_sets}_d{resistance_regions}"
    for local_sets in range(10)
    for resistance_regions in range(2)
)
# Saved generator outputs are the authoritative problem definitions. Runs do
# not require the DESDEO generator or a MATLAB installation.
DBMOPP_INSTANCE_DIR = Path(__file__).resolve().parent / "dbmopp_instances"

# Function IDs follow IOH's 24-function real-valued BBOB suite. Each pair has
# two independent, fixed affine decision maps, selected by the listed seeds.
# The twenty pairs cover smooth, ill-conditioned, multimodal, and rugged cases.
BBOB_PAIR_PROBLEMS = (
    # Sphere × Rastrigin
    ("bbob_pair_01_03", 1, 3, 2026120101, 2026120102),
    # Sphere × Rosenbrock
    ("bbob_pair_01_08", 1, 8, 2026120201, 2026120202),
    # Ellipsoid × Rastrigin
    ("bbob_pair_02_03", 2, 3, 2026120301, 2026120302),
    # Ellipsoid × Rotated Rosenbrock
    ("bbob_pair_02_09", 2, 9, 2026120401, 2026120402),
    # Rastrigin × Rosenbrock
    ("bbob_pair_03_08", 3, 8, 2026120501, 2026120502),
    # Bueche-Rastrigin × Attractive Sector
    ("bbob_pair_04_06", 4, 6, 2026120601, 2026120602),
    # Linear Slope × Step Ellipsoid
    ("bbob_pair_05_07", 5, 7, 2026120701, 2026120702),
    # Attractive Sector × Rotated Ellipsoid
    ("bbob_pair_06_10", 6, 10, 2026120801, 2026120802),
    # Step Ellipsoid × Rotated Rosenbrock
    ("bbob_pair_07_09", 7, 9, 2026120901, 2026120902),
    # Rosenbrock × Rotated Ellipsoid
    ("bbob_pair_08_10", 8, 10, 2026121001, 2026121002),
    # Discus × Sharp Ridge
    ("bbob_pair_11_13", 11, 13, 2026121101, 2026121102),
    # Discus × Schaffers F7 (moderately ill-conditioned)
    ("bbob_pair_11_18", 11, 18, 2026121201, 2026121202),
    # Bent Cigar × Sharp Ridge
    ("bbob_pair_12_13", 12, 13, 2026121301, 2026121302),
    # Bent Cigar × Schaffers F7 (highly ill-conditioned)
    ("bbob_pair_12_19", 12, 19, 2026121401, 2026121402),
    # Sharp Ridge × Schaffers F7 (moderately ill-conditioned)
    ("bbob_pair_13_18", 13, 18, 2026121501, 2026121502),
    # Different Powers × Weierstrass
    ("bbob_pair_14_16", 14, 16, 2026121601, 2026121602),
    # Rastrigin (rotated) × Schaffers F7
    ("bbob_pair_15_17", 15, 17, 2026121701, 2026121702),
    # Weierstrass × Schwefel
    ("bbob_pair_16_20", 16, 20, 2026121801, 2026121802),
    # Schaffers F7 × Schaffers F7 (highly ill-conditioned)
    ("bbob_pair_17_19", 17, 19, 2026121901, 2026121902),
    # Schaffers F7 (moderately ill-conditioned) × Schwefel
    ("bbob_pair_18_20", 18, 20, 2026122001, 2026122002),
)

# Factorial rho-MNK design: epistasis k controls interaction ruggedness; rho
# controls correlation between the two maximized objectives. The final tuple
# element is the landscape seed, held fixed across all compatible algorithms.
RHO_MNK_PROBLEMS = tuple(
    (
        f"rho_mnk_k{epistasis_k}_rho_{rho_slug}",
        epistasis_k,
        rho,
        2026100000 + epistasis_k * 100 + rho_index,
    )
    for epistasis_k in (1, 2, 5, 8)
    for rho_index, (rho_slug, rho) in enumerate(
        (
            # Directory slugs encode sign and magnitude without punctuation.
            ("m08", -0.8),
            ("m04", -0.4),
            ("p00", 0.0),
            ("p04", 0.4),
            ("p08", 0.8),
        ),
        start=1,
    )
)


def run_analyzers() -> list[Any]:
    # Per-run extrema are reduced before any fancy view is rendered.
    return [ComputedObjectiveBoundsRunAnalyzer()]


def experiment_analyzers(*, continuous: bool = False) -> list[Any]:
    # Hamming distance suits binary rho-MNK genomes; coordinate-range-
    # normalized L1 distance gives continuous DBMOPP populations a useful
    # Earth-Mover ground metric instead of treating nearly all values as unequal.
    primary_method = (
        "multi_objective_whole_population_genome/earths_mover_continuous"
        if continuous
        else "multi_objective_whole_population_genome/earths_mover_closeness"
    )
    return [
        # Metrics build and cache the family-specific whole-population OBN.
        OBNGraphMetricsAnalyzer(method_name=primary_method),
        # Fancy reuses that exact cache for its 3-D layout and spot rendering.
        WithComputedBounds(OBNFancyAnalyzer(method_name=primary_method)),
    ]


def configured_optimizer(algorithm: str, problem: Any, *, cmaes_sigma: float) -> Any:
    """Build a matched optimizer configuration for one study problem."""
    if algorithm == "a_cmaes":
        return ACMAESOptimizer(
            population_size=POPULATION_SIZE,
            parent_count=10,
            initial_sigma=cmaes_sigma,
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
            crossover_eta=15.0,
            mutation_eta=20.0,
        )
    raise ValueError(f"Unknown algorithm: {algorithm}")


def configured_experiment(name: str) -> OptimizationExperiment:
    # The directory suffix selects an optimizer; all suffixes for a given
    # problem use the same landscape seed and objective functions.
    for index, (problem_name, epistasis_k, rho, landscape_seed) in enumerate(
        RHO_MNK_PROBLEMS, start=1
    ):
        for algorithm_index, algorithm in enumerate(RHO_MNK_ALGORITHMS, start=1):
            if name != f"{problem_name}_{algorithm}":
                continue
            problem = RhoMNKLandscapeProblem(
                dimension=DIMENSION,
                # Two maximized objectives support the study's 2-D hypervolume.
                objective_count=2,
                epistasis_k=epistasis_k,
                rho=rho,
                seed=landscape_seed,
            )
            optimizer = configured_optimizer(algorithm, problem, cmaes_sigma=0.35)
            return OptimizationExperiment(
                name=name,
                target_runs=TARGET_RUNS,
                # Separate optimizer streams while retaining deterministic
                # per-problem/per-algorithm repetition seeds.
                base_seed=62000 + index * 10 + algorithm_index,
                problem=problem,
                optimizer=optimizer,
                max_iterations=ITERATIONS,
                run_analyzers=run_analyzers(),
                experiment_analyzers=experiment_analyzers(),
                # This study uses run, experiment, and study-level analysis;
                # no pre-run setup analyzer is configured.
                setup_analyzers=[],
            )
    for index, (problem_name, fid1, fid2, seed1, seed2) in enumerate(BBOB_PAIR_PROBLEMS, start=1):
        for algorithm_index, algorithm in enumerate(CONTINUOUS_ALGORITHMS, start=1):
            if name != f"{problem_name}_{algorithm}":
                continue
            problem = BBOBPairProblem(
                name=problem_name,
                dimension=8,
                function_ids=(fid1, fid2),
                instance_ids=(1, 1),
                transform_seeds=(seed1, seed2),
            )
            optimizer = configured_optimizer(algorithm, problem, cmaes_sigma=1.4)
            return OptimizationExperiment(
                name=name,
                target_runs=TARGET_RUNS,
                base_seed=82000 + index * 10 + algorithm_index,
                problem=problem,
                optimizer=optimizer,
                max_iterations=ITERATIONS,
                run_analyzers=run_analyzers(),
                experiment_analyzers=experiment_analyzers(continuous=True),
                setup_analyzers=[],
            )
    for index, problem_name in enumerate(DBMOPP_INSTANCES, start=1):
        for algorithm_index, algorithm in enumerate(CONTINUOUS_ALGORITHMS, start=1):
            if name != f"{problem_name}_{algorithm}":
                continue
            # Load the fixed generated geometry; the same artifact is used by
            # every optimizer in the line and serialized into each run configuration.
            artifact_path = DBMOPP_INSTANCE_DIR / f"{problem_name}.json"
            instance = json.loads(artifact_path.read_text(encoding="utf-8"))
            problem = DBMOPPProblem(instance=instance)
            optimizer = configured_optimizer(algorithm, problem, cmaes_sigma=0.35)
            return OptimizationExperiment(
                name=name,
                target_runs=TARGET_RUNS,
                # Use a distinct seed range from rho-MNK; the instance seed
                # inside the artifact is independent of optimizer run seeds.
                base_seed=72000 + index * 10 + algorithm_index,
                problem=problem,
                optimizer=optimizer,
                max_iterations=ITERATIONS,
                run_analyzers=run_analyzers(),
                experiment_analyzers=experiment_analyzers(continuous=True),
                setup_analyzers=[],
            )
    for index, (problem_name, problem_id, dimension) in enumerate(UF_PROBLEMS, start=1):
        for algorithm_index, algorithm in enumerate(CONTINUOUS_ALGORITHMS, start=1):
            if name != f"{problem_name}_{algorithm}":
                continue
            problem = CEC2009UFProblem(problem_id=problem_id, dimension=dimension)
            optimizer = configured_optimizer(algorithm, problem, cmaes_sigma=0.175)
            return OptimizationExperiment(
                name=name,
                target_runs=TARGET_RUNS,
                base_seed=92000 + index * 10 + algorithm_index,
                problem=problem,
                optimizer=optimizer,
                max_iterations=ITERATIONS,
                run_analyzers=run_analyzers(),
                experiment_analyzers=experiment_analyzers(continuous=True),
                setup_analyzers=[],
            )
    raise ValueError(f"Unknown experiment directory: {name}")


def configured_problem(problem_name: str) -> tuple[Any, bool, float, int]:
    """Return problem, continuous flag, A-CMA-ES sigma, and line seed."""
    for index, (name, epistasis_k, rho, landscape_seed) in enumerate(RHO_MNK_PROBLEMS, 1):
        if problem_name == name:
            return (
                RhoMNKLandscapeProblem(
                    dimension=DIMENSION,
                    objective_count=2,
                    epistasis_k=epistasis_k,
                    rho=rho,
                    seed=landscape_seed,
                ),
                False,
                0.35,
                62000 + index * 10,
            )
    for index, (name, fid1, fid2, seed1, seed2) in enumerate(BBOB_PAIR_PROBLEMS, 1):
        if problem_name == name:
            return (
                BBOBPairProblem(
                    name=name,
                    dimension=8,
                    function_ids=(fid1, fid2),
                    instance_ids=(1, 1),
                    transform_seeds=(seed1, seed2),
                ),
                True,
                1.4,
                82000 + index * 10,
            )
    if problem_name in DBMOPP_INSTANCES:
        index = DBMOPP_INSTANCES.index(problem_name) + 1
        instance = json.loads(
            (DBMOPP_INSTANCE_DIR / f"{problem_name}.json").read_text(encoding="utf-8")
        )
        return DBMOPPProblem(instance=instance), True, 0.35, 72000 + index * 10
    for index, (name, problem_id, dimension) in enumerate(UF_PROBLEMS, 1):
        if problem_name == name:
            return (
                CEC2009UFProblem(problem_id=problem_id, dimension=dimension),
                True,
                0.175,
                92000 + index * 10,
            )
    raise ValueError(f"Unknown problem line: {problem_name}")


def configured_line(problem_name: str) -> ExperimentLine:
    """Configure shared initial populations and the per-line fancy selector."""
    problem, _continuous, _sigma, line_seed = configured_problem(problem_name)
    labels = {
        "a_cmaes": "A-CMA-ES",
        "nsga2": "pymoo NSGA-II",
        "moead": "pymoo MOEA/D",
    }
    return ExperimentLine(
        name=problem_name,
        target_runs=TARGET_RUNS,
        base_seed=line_seed,
        shared_input_factory=InitialPopulationFactory(problem, POPULATION_SIZE),
        analyzers=[FancyLineAnalyzer(algorithm_labels=labels)],
    )
