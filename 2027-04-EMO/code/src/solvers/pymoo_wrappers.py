"""Alice optimizer wrappers around established pymoo implementations."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

import numpy as np
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.operators.crossover.hux import HUX
from pymoo.core.problem import ElementwiseProblem
from pymoo.decomposition.pbi import PBI
from pymoo.decomposition.tchebicheff import Tchebicheff
from pymoo.decomposition.weighted_sum import WeightedSum
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import BinaryRandomSampling, FloatRandomSampling
from pymoo.util.ref_dirs import get_reference_directions

from src.experiment import RunContext, RunResult, to_jsonable
from src.recording import PopulationRecorder
from src.observations import CandidateObservation, EvaluationCounts, StepObservation

from .base import Optimizer, shared_initial_population


PYMOO_VERSION = version("pymoo")


class AlicePymooProblem(ElementwiseProblem):
    """Expose an Alice problem through pymoo's minimization-only interface."""

    def __init__(self, problem: Any, record_evaluations: bool = True):
        self.record_evaluations = record_evaluations
        self.alice_problem = problem
        self.dimension = int(getattr(problem, "dimension"))
        self.objective_count = int(getattr(problem, "objective_count", 1))
        if self.objective_count < 1:
            raise ValueError("pymoo wrappers require at least one objective.")
        directions = list(getattr(
            problem, "objectives_minimize", [bool(getattr(problem, "minimize", True))]
        ))
        if len(directions) != self.objective_count:
            raise ValueError("objectives_minimize must match objective_count.")
        self.signs = np.asarray([1.0 if minimize else -1.0 for minimize in directions])
        self.evaluated: list[dict[str, Any]] = []
        self.pending_evaluated: list[CandidateObservation] = []
        lower, upper = problem_bounds(problem, self.dimension)
        super().__init__(n_var=self.dimension, n_obj=self.objective_count, xl=lower, xu=upper)

    def _evaluate(self, candidate: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        solution = solution_for_problem(candidate, self.alice_problem)
        objectives = np.asarray(self.alice_problem.evaluate(solution), dtype=float).reshape(-1)
        if objectives.size != self.objective_count or not np.all(np.isfinite(objectives)):
            raise ValueError(
                f"Expected {self.objective_count} finite objectives, got {objectives.tolist()}."
            )
        out["F"] = objectives * self.signs
        self.pending_evaluated.append(CandidateObservation(
            solution.copy(), objectives.tolist(), frozenset({"evaluated"}), "full"))
        if self.record_evaluations:
            self.evaluated.append({
                "solution": to_jsonable(solution),
                "objectives": objectives.tolist(),
            })


def problem_bounds(problem: Any, dimension: int) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray(getattr(problem, "lower_bounds", getattr(problem, "lower_bound", None)), dtype=float)
    upper = np.asarray(getattr(problem, "upper_bounds", getattr(problem, "upper_bound", None)), dtype=float)
    if lower.shape == ():
        lower = np.full(dimension, float(lower))
    if upper.shape == ():
        upper = np.full(dimension, float(upper))
    if lower.shape != (dimension,) or upper.shape != (dimension,):
        raise ValueError("pymoo wrappers require scalar or per-coordinate bounds.")
    if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)) or np.any(upper <= lower):
        raise ValueError("pymoo wrappers require finite, ordered bounds.")
    return lower, upper


def is_binary_problem(problem: Any) -> bool:
    if getattr(problem, "variable_type", None) == "binary":
        return True
    metadata = getattr(problem, "metadata", {})
    return isinstance(metadata, dict) and metadata.get("variable_type") == "binary"


def solution_for_problem(candidate: Any, problem: Any) -> np.ndarray:
    values = np.asarray(candidate).reshape(-1)
    if is_binary_problem(problem):
        return (values >= 0.5).astype(int)
    return values.astype(float)


def variation_operators(problem: Any, crossover_probability: float, crossover_eta: float,
                        mutation_probability: float | None, mutation_eta: float) -> dict[str, Any]:
    if is_binary_problem(problem):
        return {
            "sampling": BinaryRandomSampling(),
            "crossover": TwoPointCrossover(prob=crossover_probability),
            "mutation": BitflipMutation(prob_var=mutation_probability),
        }
    return {
        "sampling": FloatRandomSampling(),
        "crossover": SBX(prob=crossover_probability, eta=crossover_eta),
        "mutation": PM(prob_var=mutation_probability, eta=mutation_eta),
    }


def run_pymoo_algorithm(optimizer_name: str, algorithm: Any, problem: Any,
                        context: RunContext, max_iterations: int,
                        configuration: dict[str, Any]) -> RunResult:
    if max_iterations <= 0:
        return RunResult(metadata={"optimizer": optimizer_name, "evaluations": 0})
    adapted = AlicePymooProblem(problem, context.save_evaluated_samples)
    algorithm.setup(
        adapted,
        termination=("n_gen", max_iterations),
        seed=context.seed,
        verbose=False,
    )
    recorder = PopulationRecorder(context, problem)
    iteration = 0
    reported_generation = None
    while algorithm.has_next():
        algorithm.next()
        generation = int(algorithm.n_gen)
        if generation == reported_generation:
            continue
        reported_generation = generation
        population = algorithm.pop.get("X")
        kept = tuple(CandidateObservation(solution_for_problem(candidate, problem).copy(), objectives.tolist())
                     for candidate, objectives in zip(population, np.asarray(algorithm.pop.get("F")) * adapted.signs))
        evaluated = tuple(adapted.pending_evaluated)
        adapted.pending_evaluated.clear()
        recorder.observe(StepObservation(iteration, evaluated + kept,
                                        EvaluationCounts(full=len(evaluated)), "generation"))
        iteration += 1

    optimum = algorithm.opt.get("X") if algorithm.opt is not None else np.empty((0, adapted.dimension))
    optimum_values = algorithm.opt.get("F") if algorithm.opt is not None else np.empty((0, adapted.objective_count))
    if np.asarray(optimum).ndim == 1:
        optimum = np.asarray(optimum).reshape(1, -1)
        optimum_values = np.asarray(optimum_values).reshape(1, -1)
    archive = []
    for candidate, minimized_objectives in zip(optimum, optimum_values):
        solution = solution_for_problem(candidate, problem)
        objectives = np.asarray(minimized_objectives, dtype=float) * adapted.signs
        archive.append({"solution": to_jsonable(solution), "objectives": objectives.tolist()})
    metadata = {
        "optimizer": optimizer_name,
        "backend": "pymoo",
        "backend_version": PYMOO_VERSION,
        "seed": context.seed,
        "evaluations": int(algorithm.evaluator.n_eval),
        "archive_size": len(archive),
        "archive": archive,
        **configuration,
    }
    steps = recorder.finish()
    metadata.update(recorder.metadata())
    if context.save_evaluated_samples:
        metadata["samples"] = adapted.evaluated
    return RunResult(steps=steps, metadata=to_jsonable(metadata))


@dataclass
class PymooGAOptimizer(Optimizer):
    """pymoo GA with its documented binary recipe or continuous defaults."""

    name: str = "pymoo_ga"
    population_size: int = 100
    offspring_size: int | None = None
    eliminate_duplicates: bool = True

    def run(self, problem: Any, context: RunContext, max_iterations: int) -> RunResult:
        if int(getattr(problem, "objective_count", 1)) != 1:
            raise ValueError("PymooGAOptimizer requires a single objective.")
        if self.population_size <= 1:
            raise ValueError("population_size must be greater than one.")
        if self.offspring_size is not None and self.offspring_size <= 0:
            raise ValueError("offspring_size must be positive or None.")
        operators = {}
        if is_binary_problem(problem):
            operators = dict(sampling=BinaryRandomSampling(), crossover=HUX(),
                             mutation=BitflipMutation())
        shared = shared_initial_population(context, self.population_size, problem.dimension)
        if shared is not None:
            if is_binary_problem(problem) and not np.all(np.isin(shared, [0, 1])):
                raise ValueError("Binary initial_population must contain only 0 and 1.")
            operators["sampling"] = shared.astype(bool) if is_binary_problem(problem) else shared
        algorithm = GA(pop_size=self.population_size, n_offsprings=self.offspring_size,
                       eliminate_duplicates=self.eliminate_duplicates, **operators)
        return run_pymoo_algorithm(
            self.name, algorithm, problem, context, max_iterations,
            {**self.to_json(), "optimizer": self.name,
             "implementation": "pymoo.algorithms.soo.nonconvex.ga.GA",
             "variable_mode": "binary" if is_binary_problem(problem) else "continuous",
             "population_semantics": "surviving_population_after_generation"},
        )

    def to_json(self) -> dict[str, Any]:
        return {**super().to_json(), "backend": "pymoo", "backend_version": PYMOO_VERSION,
                "population_size": self.population_size, "offspring_size": self.offspring_size,
                "eliminate_duplicates": self.eliminate_duplicates}


@dataclass
class PymooNSGAIIOptimizer(Optimizer):
    """NSGA-II supplied by pymoo, adapted to Alice's result contract."""

    name: str = "pymoo_nsga_ii"
    population_size: int = 80
    offspring_size: int | None = None
    crossover_probability: float = 0.9
    mutation_probability: float | None = None
    crossover_eta: float = 15.0
    mutation_eta: float = 20.0
    eliminate_duplicates: bool = False

    def run(self, problem: Any, context: RunContext, max_iterations: int) -> RunResult:
        if self.population_size <= 1:
            raise ValueError("population_size must be greater than one.")
        operators = variation_operators(
            problem, self.crossover_probability, self.crossover_eta,
            self.mutation_probability, self.mutation_eta,
        )
        shared = shared_initial_population(
            context, self.population_size, int(getattr(problem, "dimension"))
        )
        if shared is not None:
            operators["sampling"] = shared
        algorithm = NSGA2(
            pop_size=self.population_size,
            n_offsprings=self.offspring_size,
            eliminate_duplicates=self.eliminate_duplicates,
            **operators,
        )
        return run_pymoo_algorithm(
            self.name, algorithm, problem, context, max_iterations,
            {
                "implementation": "pymoo.algorithms.moo.nsga2.NSGA2",
                "literature_doi": "10.1109/4235.996017",
                "population_size": self.population_size,
                "offspring_size": self.offspring_size or self.population_size,
                "crossover_probability": self.crossover_probability,
                "mutation_probability": self.mutation_probability,
                "crossover_eta": self.crossover_eta,
                "mutation_eta": self.mutation_eta,
                "eliminate_duplicates": self.eliminate_duplicates,
                "variable_mode": "binary" if is_binary_problem(problem) else "continuous",
            },
        )

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data.update(to_jsonable({
            "backend": "pymoo", "backend_version": PYMOO_VERSION,
            "population_size": self.population_size, "offspring_size": self.offspring_size,
            "crossover_probability": self.crossover_probability,
            "mutation_probability": self.mutation_probability,
            "crossover_eta": self.crossover_eta, "mutation_eta": self.mutation_eta,
            "eliminate_duplicates": self.eliminate_duplicates,
        }))
        return data


@dataclass
class PymooMOEADOptimizer(Optimizer):
    """MOEA/D supplied by pymoo, adapted to Alice's result contract."""

    name: str = "pymoo_moead"
    population_size: int = 80
    neighborhood_size: int = 20
    neighborhood_mating_probability: float = 0.9
    decomposition: str = "auto"
    crossover_probability: float = 1.0
    mutation_probability: float | None = None
    crossover_eta: float = 20.0
    mutation_eta: float = 20.0

    def run(self, problem: Any, context: RunContext, max_iterations: int) -> RunResult:
        objective_count = int(getattr(problem, "objective_count", 1))
        if objective_count <= 1:
            raise ValueError("PymooMOEADOptimizer requires vector objectives.")
        if self.population_size <= 1:
            raise ValueError("population_size must be greater than one.")
        if self.neighborhood_size <= 0 or self.neighborhood_size > self.population_size:
            raise ValueError("neighborhood_size must be in [1, population_size].")
        if not 0.0 <= self.neighborhood_mating_probability <= 1.0:
            raise ValueError("neighborhood_mating_probability must be in [0, 1].")
        ref_dirs = reference_directions(objective_count, self.population_size, context.seed)
        operators = variation_operators(
            problem, self.crossover_probability, self.crossover_eta,
            self.mutation_probability, self.mutation_eta,
        )
        shared = shared_initial_population(
            context, self.population_size, int(getattr(problem, "dimension"))
        )
        if shared is not None:
            operators["sampling"] = shared
        algorithm = MOEAD(
            ref_dirs=ref_dirs,
            n_neighbors=self.neighborhood_size,
            decomposition=decomposition_object(self.decomposition),
            prob_neighbor_mating=self.neighborhood_mating_probability,
            **operators,
        )
        return run_pymoo_algorithm(
            self.name, algorithm, problem, context, max_iterations,
            {
                "implementation": "pymoo.algorithms.moo.moead.MOEAD",
                "literature_doi": "10.1109/TEVC.2007.892759",
                "population_size": len(ref_dirs),
                "requested_population_size": self.population_size,
                "reference_directions": ref_dirs.tolist(),
                "neighborhood_size": self.neighborhood_size,
                "neighborhood_mating_probability": self.neighborhood_mating_probability,
                "decomposition": self.decomposition,
                "crossover_probability": self.crossover_probability,
                "mutation_probability": self.mutation_probability,
                "crossover_eta": self.crossover_eta,
                "mutation_eta": self.mutation_eta,
                "variable_mode": "binary" if is_binary_problem(problem) else "continuous",
            },
        )

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data.update(to_jsonable({
            "backend": "pymoo", "backend_version": PYMOO_VERSION,
            "population_size": self.population_size,
            "neighborhood_size": self.neighborhood_size,
            "neighborhood_mating_probability": self.neighborhood_mating_probability,
            "decomposition": self.decomposition,
            "crossover_probability": self.crossover_probability,
            "mutation_probability": self.mutation_probability,
            "crossover_eta": self.crossover_eta, "mutation_eta": self.mutation_eta,
        }))
        return data


def reference_directions(objective_count: int, population_size: int, seed: int) -> np.ndarray:
    if objective_count == 2:
        first = np.linspace(0.0, 1.0, population_size)
        return np.column_stack([first, 1.0 - first])
    return np.asarray(
        get_reference_directions("energy", objective_count, population_size, seed=seed),
        dtype=float,
    )


def decomposition_object(name: str) -> Any:
    normalized = name.lower().replace("-", "_")
    if normalized == "auto":
        return None
    if normalized in ("tchebycheff", "tchebicheff"):
        return Tchebicheff()
    if normalized in ("pbi", "penalty_boundary_intersection"):
        return PBI()
    if normalized in ("weighted_sum", "weighted"):
        return WeightedSum()
    raise ValueError("decomposition must be auto, tchebycheff, pbi, or weighted_sum.")
