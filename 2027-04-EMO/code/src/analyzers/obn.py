from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from html import escape
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from src.experiment import Experiment, JsonDict, to_jsonable
from src.problem_descriptions import description_metadata, markdown_to_html, materialize_description
from src.storage import read_json, write_json

from .base import Analyzer, AnalyzerLevel
from .common import completed_run_dirs
from .pca import load_trace_steps, write_metadata

import matplotlib.pyplot as plt

SUGGESTED_THRESHOLD_STEP = 0.001


__all__ = [
    "BestIndividualPerGenerationSpotDetector",
    "ConsecutiveSpotTransitionPolicy",
    "EarthMoverPopulationSpotMatcher",
    "ExactGenotypeSpotMatcher",
    "MultiObjectiveHypervolumeBestSpotDetector",
    "MultiObjectiveWholePopulationGenomeSpotDetector",
    "OBNAnalysisMethod",
    "OBNGraphArtifactsAnalyzer",
    "OBNGraphMetricsAnalyzer",
    "OptimizationBehaviorNetworkAnalyzer",
    "SpotDetector",
    "SpotMatcher",
    "TransitionPolicy",
    "WholePopulationGenomeSpotDetector",
    "aggregate_spot_network",
    "canonical_state_key",
    "extract_transitions",
    "match_observations",
    "load_or_build_population_obn_cache",
    "population_obn_artifact",
]

POPULATION_OBN_CACHE_SCHEMA = "alice.population_obn_cache.v3"
POPULATION_OBN_CACHE_FILENAME = "obn_population_cache.json"
POPULATION_OBN_ARTIFACT_DIRECTORY = "obn_graphs"
POPULATION_OBN_METRICS_DIRECTORY = "obn_graph_metrics"
DEFAULT_POPULATION_DISTANCE_SPECS = tuple(
    {"id": name, "label": label, "distance": name}
    for name, label in (
        ("earth_mover", "Earth mover"),
        ("minimum_pairwise", "Minimum pairwise"),
        ("centroid", "Centroid"),
        ("symmetric_chamfer", "Symmetric Chamfer"),
        ("symmetric_hausdorff", "Symmetric Hausdorff"),
        ("sinkhorn", "Sinkhorn"),
    )
)

OBN_FLAVORS = (
    "population_genome",
    "archive_genome",
    "population_objective",
    "archive_objective",
    "stn_moo",
)

OBN_FLAVOR_LABELS = {
    "population_genome": "Population · genome",
    "archive_genome": "Archive · genome",
    "population_objective": "Population · objective",
    "archive_objective": "Archive · objective",
    "stn_moo": "STN · decomposition baseline",
    "stn_so": "STN · best-individual trajectory",
}


@dataclass(frozen=True)
class SpotObservation:
    observation_id: str
    run_dir: str
    run_id: str | None
    run_index: int | None
    sequence_index: int
    iteration: int
    evaluation_count: int
    state: Any
    objective_value: float | None = None
    metadata: JsonDict = field(default_factory=dict)

    def to_json(self) -> JsonDict:
        return to_jsonable(asdict(self))


@dataclass(frozen=True)
class MatchedSpotObservation:
    observation: SpotObservation
    spot_id: str

    def to_json(self) -> JsonDict:
        data = self.observation.to_json()
        data["spot_id"] = self.spot_id
        return data


@dataclass(frozen=True)
class SpotDefinition:
    spot_id: str
    representative_state: Any
    canonical_key: str
    observation_count: int
    objective_values: list[float]
    representative_observation_id: str | None = None

    def to_json(self) -> JsonDict:
        return to_jsonable(asdict(self))


@dataclass(frozen=True)
class SpotTransition:
    run_dir: str
    run_id: str | None
    run_index: int | None
    transition_index: int
    source: str
    target: str
    source_observation_id: str
    target_observation_id: str
    source_sequence_index: int
    target_sequence_index: int
    source_iteration: int
    target_iteration: int

    def to_json(self) -> JsonDict:
        return to_jsonable(asdict(self))


class SpotDetector(Protocol):
    def detect(
        self,
        steps: list[JsonDict],
        problem: Any,
        run_dir: Path,
        status: JsonDict,
    ) -> list[SpotObservation]:
        """Return ordered spot observations detected in one completed run."""

    def metadata(self) -> JsonDict:
        """Return reproducibility metadata for the detection policy."""

    def limitation(self) -> str:
        """Return a concise statement of the policy's scientific limitation."""


class SpotMatcher(Protocol):
    def match(
        self,
        observations: list[SpotObservation],
    ) -> tuple[list[MatchedSpotObservation], list[SpotDefinition]]:
        """Assign each observation to a spot and return the spot registry."""

    def metadata(self) -> JsonDict:
        """Return reproducibility metadata for the matching policy."""

    def limitation(self) -> str:
        """Return a concise statement of the policy's scientific limitation."""


class TransitionPolicy(Protocol):
    def extract(
        self,
        matched_observations: list[MatchedSpotObservation],
    ) -> list[SpotTransition]:
        """Return transition records for one run's matched observations."""

    def metadata(self) -> JsonDict:
        """Return reproducibility metadata for transition extraction."""

    def limitation(self) -> str:
        """Return a concise statement of the policy's scientific limitation."""


@dataclass(frozen=True)
class BestIndividualPerGenerationSpotDetector:
    """Detect one observation per generation: the current best individual."""

    require_evaluable_problem: bool = True

    def detect(
        self,
        steps: list[JsonDict],
        problem: Any,
        run_dir: Path,
        status: JsonDict,
    ) -> list[SpotObservation]:
        if not hasattr(problem, "evaluate"):
            if self.require_evaluable_problem:
                raise ValueError("BestIndividualPerGenerationSpotDetector requires evaluate().")
            return []

        minimize = bool(getattr(problem, "minimize", True))
        observations: list[SpotObservation] = []
        for sequence_index, step in enumerate(steps):
            current = step.get("current_solutions") or []
            if not current:
                continue

            values = [float(problem.evaluate(solution)) for solution in current]
            best_index = int(np.argmin(values) if minimize else np.argmax(values))
            observation_id = f"{run_dir.name}:{len(observations):06d}"
            observations.append(
                SpotObservation(
                    observation_id=observation_id,
                    run_dir=run_dir.name,
                    run_id=status.get("run_id"),
                    run_index=status.get("run_index"),
                    sequence_index=len(observations),
                    iteration=int(step["iteration"]),
                    evaluation_count=int(step["evaluation_count"]),
                    state=current[best_index],
                    objective_value=values[best_index],
                    metadata={
                        "candidate_index": best_index,
                        "frame_size": len(current),
                    },
                )
            )
        return observations

    def metadata(self) -> JsonDict:
        return {
            "type": "best_individual_per_generation",
            "require_evaluable_problem": self.require_evaluable_problem,
        }

    def limitation(self) -> str:
        return (
            "This first-slice detector treats the best current individual in "
            "each generation as a detected spot observation; it does not solve "
            "the open partial-convergence semantics."
        )


@dataclass(frozen=True)
class WholePopulationGenomeSpotDetector:
    """Detect one observation per generation from the sorted whole population."""

    require_evaluable_problem: bool = True

    def detect(
        self,
        steps: list[JsonDict],
        problem: Any,
        run_dir: Path,
        status: JsonDict,
    ) -> list[SpotObservation]:
        if not hasattr(problem, "evaluate") and self.require_evaluable_problem:
            raise ValueError("WholePopulationGenomeSpotDetector requires evaluate().")

        minimize = bool(getattr(problem, "minimize", True))
        observations: list[SpotObservation] = []
        for step in steps:
            current = step.get("current_solutions") or []
            if not current:
                continue
            population = sorted_population(current)
            if not population:
                continue
            values = (
                [float(problem.evaluate(solution)) for solution in current]
                if hasattr(problem, "evaluate")
                else []
            )
            observation_id = f"{run_dir.name}:{len(observations):06d}"
            observations.append(
                SpotObservation(
                    observation_id=observation_id,
                    run_dir=run_dir.name,
                    run_id=status.get("run_id"),
                    run_index=status.get("run_index"),
                    sequence_index=len(observations),
                    iteration=int(step["iteration"]),
                    evaluation_count=int(step["evaluation_count"]),
                    state=population,
                    objective_value=(
                        (min(values) if minimize else max(values)) if values else None
                    ),
                    metadata={
                        "population": population,
                        "population_size": len(population),
                        "genome_length": len(population[0]),
                        "state_encoding": "lexicographically_sorted_multiset",
                        "objective_summary": summarize_values(values),
                    },
                )
            )
        return observations

    def metadata(self) -> JsonDict:
        return {
            "type": "whole_population_genome",
            "require_evaluable_problem": self.require_evaluable_problem,
            "state_encoding": "lexicographically_sorted_multiset",
        }

    def limitation(self) -> str:
        return (
            "This detector treats the whole survivor population as the observed "
            "state as a lexicographically sorted multiset of individual genomes, "
            "preserving rows and duplicates. It observes the whole population."
        )


@dataclass(frozen=True)
class MultiObjectiveHypervolumeBestSpotDetector:
    """Detect one Pareto-front individual per generation using HV contribution."""

    require_evaluable_problem: bool = True

    def detect(
        self,
        steps: list[JsonDict],
        problem: Any,
        run_dir: Path,
        status: JsonDict,
    ) -> list[SpotObservation]:
        if not hasattr(problem, "evaluate"):
            if self.require_evaluable_problem:
                raise ValueError(
                    "MultiObjectiveHypervolumeBestSpotDetector requires evaluate()."
                )
            return []

        objective_count = int(getattr(problem, "objective_count", 1))
        if objective_count != 2:
            raise ValueError(
                "MultiObjectiveHypervolumeBestSpotDetector currently supports "
                "two objectives."
            )
        objectives_minimize = list(
            getattr(problem, "objectives_minimize", [True] * objective_count)
        )

        observations: list[SpotObservation] = []
        for sequence_index, step in enumerate(steps):
            current = step.get("current_solutions") or []
            if not current:
                continue
            objective_matrix = evaluate_objective_matrix(current, problem, objective_count)
            if objective_matrix.size == 0:
                continue
            reference = hypervolume_reference_point(
                objective_matrix,
                objectives_minimize,
                problem,
            )
            contributions = exclusive_hypervolume_contributions_2d(
                objective_matrix,
                objectives_minimize,
                reference,
            )
            best_index = int(
                max(
                    range(len(current)),
                    key=lambda index: (
                        contributions[index],
                        *objective_preference_key(
                            objective_matrix[index],
                            objectives_minimize,
                        ),
                        -index,
                    ),
                )
            )
            front_mask = pareto_front_mask(objective_matrix, objectives_minimize)
            observation_id = f"{run_dir.name}:{len(observations):06d}"
            observations.append(
                SpotObservation(
                    observation_id=observation_id,
                    run_dir=run_dir.name,
                    run_id=status.get("run_id"),
                    run_index=status.get("run_index"),
                    sequence_index=len(observations),
                    iteration=int(step["iteration"]),
                    evaluation_count=int(step["evaluation_count"]),
                    state=current[best_index],
                    objective_value=float(contributions[best_index]),
                    metadata={
                        "candidate_index": best_index,
                        "frame_size": len(current),
                        "objective_vector": objective_matrix[best_index].tolist(),
                        "objective_vectors": objective_matrix.tolist(),
                        "hypervolume_contribution": float(contributions[best_index]),
                        "population_hypervolume": float(
                            hypervolume_2d_minimization(
                                comparable_objective_values(
                                    objective_matrix[front_mask],
                                    objectives_minimize,
                                ),
                                reference,
                            )
                        ),
                        "pareto_front_size": int(np.count_nonzero(front_mask)),
                        "selection_rule": (
                            "largest exclusive hypervolume contribution among "
                            "current population candidates"
                        ),
                    },
                )
            )
        return observations

    def metadata(self) -> JsonDict:
        return {
            "type": "multi_objective_hv_best_per_generation",
            "require_evaluable_problem": self.require_evaluable_problem,
            "objective_value": "exclusive_hypervolume_contribution",
        }

    def limitation(self) -> str:
        return (
            "For each generation this detector picks one current individual by "
            "largest exclusive two-objective hypervolume contribution. It is a "
            "display-oriented representative, not a complete multi-objective "
            "convergence-state definition."
        )


@dataclass(frozen=True)
class MultiObjectiveWholePopulationGenomeSpotDetector:
    """Detect one whole-population observation with Pareto/HV metadata."""

    require_evaluable_problem: bool = True

    def detect(
        self,
        steps: list[JsonDict],
        problem: Any,
        run_dir: Path,
        status: JsonDict,
    ) -> list[SpotObservation]:
        if not hasattr(problem, "evaluate") and self.require_evaluable_problem:
            raise ValueError(
                "MultiObjectiveWholePopulationGenomeSpotDetector requires evaluate()."
            )

        objective_count = int(getattr(problem, "objective_count", 1))
        if objective_count != 2:
            raise ValueError(
                "MultiObjectiveWholePopulationGenomeSpotDetector currently supports "
                "two objectives."
            )
        objectives_minimize = list(
            getattr(problem, "objectives_minimize", [True] * objective_count)
        )

        observations: list[SpotObservation] = []
        for step in steps:
            current = step.get("current_solutions") or []
            if not current:
                continue
            population = sorted_population(current)
            if not population:
                continue
            objective_matrix = evaluate_objective_matrix(population, problem, objective_count)
            if objective_matrix.size == 0:
                continue
            front_mask = pareto_front_mask(objective_matrix, objectives_minimize)
            reference = hypervolume_reference_point(
                objective_matrix,
                objectives_minimize,
                problem,
            )
            population_hv = hypervolume_2d_minimization(
                comparable_objective_values(objective_matrix[front_mask], objectives_minimize),
                reference,
            )
            observation_id = f"{run_dir.name}:{len(observations):06d}"
            observations.append(
                SpotObservation(
                    observation_id=observation_id,
                    run_dir=run_dir.name,
                    run_id=status.get("run_id"),
                    run_index=status.get("run_index"),
                    sequence_index=len(observations),
                    iteration=int(step["iteration"]),
                    evaluation_count=int(step["evaluation_count"]),
                    state=population,
                    objective_value=float(population_hv),
                    metadata={
                        "population": population,
                        "population_size": len(population),
                        "genome_length": len(population[0]),
                        "state_encoding": "lexicographically_sorted_multiset",
                        "objective_vectors": objective_matrix.tolist(),
                        "objective_summary": summarize_objective_matrix(objective_matrix),
                        "pareto_front_size": int(np.count_nonzero(front_mask)),
                        "population_hypervolume": float(population_hv),
                    },
                )
            )
        return observations

    def metadata(self) -> JsonDict:
        return {
            "type": "multi_objective_whole_population_genome",
            "require_evaluable_problem": self.require_evaluable_problem,
            "state_encoding": "lexicographically_sorted_multiset",
            "objective_value": "population_hypervolume",
        }

    def limitation(self) -> str:
        return (
            "This detector treats the whole survivor population as the observed "
            "state and uses two-objective dominated hypervolume as its scalar "
            "display value. It preserves population-genome matching but does "
            "not solve general multi-objective spot semantics."
        )


@dataclass(frozen=True)
class MultiObjectiveSetSpotDetector:
    """Represent each generation by one of the four canonical OBN set flavors."""

    flavor: str = "population_genome"

    def detect(
        self,
        steps: list[JsonDict],
        problem: Any,
        run_dir: Path,
        status: JsonDict,
    ) -> list[SpotObservation]:
        if self.flavor not in OBN_FLAVORS:
            raise ValueError(f"Unknown OBN flavor: {self.flavor}")
        objective_count = int(getattr(problem, "objective_count", 1))
        if objective_count <= 1:
            raise ValueError("OBN set flavors require a multi-objective problem.")
        directions = list(getattr(problem, "objectives_minimize", [True] * objective_count))
        if len(directions) != objective_count:
            raise ValueError("objectives_minimize must match objective_count.")

        archive_solutions: list[list[float]] = []
        archive_objectives = np.empty((0, objective_count), dtype=float)
        observations: list[SpotObservation] = []
        for step in steps:
            current = step.get("current_solutions") or []
            population = sorted_population(current)
            if not population:
                continue
            objectives = evaluate_objective_matrix(population, problem, objective_count)
            if len(objectives) != len(population):
                continue
            archive_solutions, archive_objectives = update_unbounded_observed_archive(
                archive_solutions,
                archive_objectives,
                population,
                objectives,
                directions,
            )
            use_archive = self.flavor.startswith("archive_")
            use_objectives = self.flavor.endswith("_objective")
            selected_solutions = archive_solutions if use_archive else population
            selected_objectives = archive_objectives if use_archive else objectives
            state_set = (
                sorted_numeric_rows(selected_objectives.tolist())
                if use_objectives
                else sorted_numeric_rows(selected_solutions)
            )
            if not state_set:
                continue
            quality = objective_set_quality(selected_objectives, directions, problem)
            observation_id = f"{run_dir.name}:{len(observations):06d}"
            observations.append(
                SpotObservation(
                    observation_id=observation_id,
                    run_dir=run_dir.name,
                    run_id=status.get("run_id"),
                    run_index=status.get("run_index"),
                    sequence_index=len(observations),
                    iteration=int(step["iteration"]),
                    evaluation_count=int(step["evaluation_count"]),
                    state=state_set,
                    objective_value=quality,
                    metadata={
                        "population": state_set,
                        "population_size": len(state_set),
                        "genome_length": len(state_set[0]),
                        "flavor": self.flavor,
                        "state_space": "objective" if use_objectives else "genome",
                        "state_source": "archive" if use_archive else "population",
                        "state_encoding": "lexicographically_sorted_multiset",
                        "objective_vectors": selected_objectives.tolist(),
                        "objective_summary": summarize_objective_matrix(selected_objectives),
                        "pareto_front_size": int(
                            np.count_nonzero(pareto_front_mask(selected_objectives, directions))
                        ),
                        "archive_provenance": (
                            "unbounded_nondominated_union_of_recorded_generation_populations"
                            if use_archive else None
                        ),
                        "quality_measure": (
                            "fixed_reference_hypervolume"
                            if fixed_objective_bounds(problem, objective_count) is not None
                            else "negative_mean_comparable_objective_sum"
                        ),
                    },
                )
            )
        return observations

    def metadata(self) -> JsonDict:
        return {
            "type": "multi_objective_set",
            "flavor": self.flavor,
            "state_space": "objective" if self.flavor.endswith("_objective") else "genome",
            "state_source": "archive" if self.flavor.startswith("archive_") else "population",
            "archive_policy": (
                "unbounded_nondominated_union_of_recorded_generation_populations"
                if self.flavor.startswith("archive_") else None
            ),
        }

    def limitation(self) -> str:
        if self.flavor.startswith("archive_"):
            return (
                "The archive is unbounded and nondominated, but is reconstructed from "
                "candidates stored in recorded survivor populations; rejected evaluations "
                "that were never written to the trace cannot be recovered."
            )
        return "Each recorded generation contributes exactly one set-valued observation."


@dataclass(frozen=True)
class ExactGenotypeSpotMatcher:
    """Assign spot identity by exact serialized genotype equality."""

    spot_id_prefix: str = "spot"

    def match(
        self,
        observations: list[SpotObservation],
    ) -> tuple[list[MatchedSpotObservation], list[SpotDefinition]]:
        observations_by_key: dict[str, list[SpotObservation]] = {}
        representative_by_key: dict[str, Any] = {}
        for observation in observations:
            key = canonical_state_key(observation.state)
            observations_by_key.setdefault(key, []).append(observation)
            representative_by_key.setdefault(key, observation.state)

        spot_id_by_key = {
            key: f"{self.spot_id_prefix}-{index:06d}"
            for index, key in enumerate(sorted(observations_by_key), start=1)
        }
        matched = [
            MatchedSpotObservation(
                observation=observation,
                spot_id=spot_id_by_key[canonical_state_key(observation.state)],
            )
            for observation in observations
        ]
        spots = [
            SpotDefinition(
                spot_id=spot_id_by_key[key],
                representative_state=representative_by_key[key],
                canonical_key=key,
                observation_count=len(items),
                objective_values=[
                    float(item.objective_value)
                    for item in items
                    if item.objective_value is not None
                ],
            )
            for key, items in sorted(observations_by_key.items())
        ]
        return matched, spots

    def metadata(self) -> JsonDict:
        return {
            "type": "exact_genotype",
            "spot_id_prefix": self.spot_id_prefix,
            "canonicalization": "json_sorted_to_jsonable_state",
        }

    def limitation(self) -> str:
        return (
            "Only exactly equal serialized genotypes are merged. Continuous "
            "near-equivalence and local-search endpoint matching are unresolved."
        )


@dataclass(frozen=True)
class EarthMoverPopulationSpotMatcher:
    """Merge population states using a configurable population distance."""

    threshold: float = 0.03
    candidate_limit: int = 6
    spot_id_prefix: str = "spot"
    ground_distance: str = "normalized_hamming"
    coordinate_range: float = 1.0
    population_distance: str = "earth_mover"
    sinkhorn_regularization: float = 0.05
    sinkhorn_iterations: int = 200

    def match(
        self,
        observations: list[SpotObservation],
    ) -> tuple[list[MatchedSpotObservation], list[SpotDefinition]]:
        if self.threshold < 0.0:
            raise ValueError("threshold must be non-negative.")
        if self.ground_distance not in ("normalized_hamming", "normalized_l1"):
            raise ValueError("Unsupported population ground distance.")
        if self.coordinate_range <= 0.0:
            raise ValueError("coordinate_range must be positive.")
        if self.population_distance not in POPULATION_DISTANCE_NAMES:
            raise ValueError("Unsupported population distance.")

        representatives: list[SpotObservation] = []
        members: list[list[SpotObservation]] = []
        matched: list[MatchedSpotObservation] = []
        cache: dict[tuple[str, str], float] = {}
        centroid_cache: dict[str, list[float]] = {}

        for observation in observations:
            selected_index = None
            selected_distance = float("inf")
            candidates = (
                population_distance_candidates(
                    observation, representatives, self.candidate_limit,
                    centroid_cache, coordinate_range=self.coordinate_range,
                )
                if self.population_distance == "earth_mover"
                else [(index, 0.0) for index in range(len(representatives))]
            )
            for index, lower_bound in candidates:
                if lower_bound > self.threshold:
                    continue
                representative = representatives[index]
                distance = population_distance_between_observations(
                    observation,
                    representative,
                    cache,
                    population_distance=self.population_distance,
                    ground_distance=self.ground_distance,
                    coordinate_range=self.coordinate_range,
                    sinkhorn_regularization=self.sinkhorn_regularization,
                    sinkhorn_iterations=self.sinkhorn_iterations,
                )
                same_population = observation.state == representative.state
                within_threshold = self.threshold > 0.0 and distance <= self.threshold
                if (same_population or within_threshold) and distance < selected_distance:
                    selected_index = index
                    selected_distance = distance
            if selected_index is None:
                selected_index = len(representatives)
                representatives.append(observation)
                members.append([])
            members[selected_index].append(observation)
            matched.append(
                MatchedSpotObservation(
                    observation=observation,
                    spot_id=f"{self.spot_id_prefix}-{selected_index + 1:06d}",
                )
            )

        spots = []
        for index, representative in enumerate(representatives):
            items = members[index]
            spots.append(
                SpotDefinition(
                    spot_id=f"{self.spot_id_prefix}-{index + 1:06d}",
                    representative_state=representative.state,
                    canonical_key=canonical_state_key(representative.state),
                    observation_count=len(items),
                    objective_values=[
                        float(item.objective_value)
                        for item in items
                        if item.objective_value is not None
                    ],
                )
            )
        return matched, spots

    def metadata(self) -> JsonDict:
        return {
            "type": "population_distance",
            "population_distance": self.population_distance,
            "threshold": self.threshold,
            "candidate_limit": self.candidate_limit,
            "spot_id_prefix": self.spot_id_prefix,
            "ground_distance": self.ground_distance,
            "coordinate_range": self.coordinate_range,
            "sinkhorn_regularization": self.sinkhorn_regularization,
            "sinkhorn_iterations": self.sinkhorn_iterations,
            "weights": "uniform_individual_weights",
            "clustering": "online_nearest_representative_within_threshold",
            "candidate_pruning": (
                "nearest_population_centroids_before_exact_emd"
                if self.population_distance == "earth_mover" else "none"
            ),
        }

    def limitation(self) -> str:
        return (
            "Population spots are merged when their Earth mover's distance to an "
            "existing representative is at most the configured threshold. This is "
            "an explicit online representative-assignment policy, not a claim that "
            "threshold closeness is transitive. For scalability, exact EMD is "
            "computed only for the closest representative candidates according to "
            "a population-centroid lower bound."
        )


@dataclass(frozen=True)
class ConsecutiveSpotTransitionPolicy:
    """Extract temporal transitions between consecutive detected spots."""

    collapse_consecutive_duplicates: bool = True
    include_self_transitions: bool = False

    def extract(
        self,
        matched_observations: list[MatchedSpotObservation],
    ) -> list[SpotTransition]:
        if not matched_observations:
            return []

        sequence = sorted(
            matched_observations,
            key=lambda item: (
                item.observation.sequence_index,
                item.observation.iteration,
                item.observation.observation_id,
            ),
        )
        if self.collapse_consecutive_duplicates:
            collapsed = [sequence[0]]
            for item in sequence[1:]:
                if item.spot_id != collapsed[-1].spot_id:
                    collapsed.append(item)
            sequence = collapsed

        transitions: list[SpotTransition] = []
        for source, target in zip(sequence, sequence[1:]):
            if source.spot_id == target.spot_id and not self.include_self_transitions:
                continue
            observation = source.observation
            target_observation = target.observation
            transitions.append(
                SpotTransition(
                    run_dir=observation.run_dir,
                    run_id=observation.run_id,
                    run_index=observation.run_index,
                    transition_index=len(transitions),
                    source=source.spot_id,
                    target=target.spot_id,
                    source_observation_id=observation.observation_id,
                    target_observation_id=target_observation.observation_id,
                    source_sequence_index=observation.sequence_index,
                    target_sequence_index=target_observation.sequence_index,
                    source_iteration=observation.iteration,
                    target_iteration=target_observation.iteration,
                )
            )
        return transitions

    def metadata(self) -> JsonDict:
        return {
            "type": "consecutive_spot_transitions",
            "collapse_consecutive_duplicates": self.collapse_consecutive_duplicates,
            "include_self_transitions": self.include_self_transitions,
        }

    def limitation(self) -> str:
        return (
            "Transitions are extracted from consecutive detected observations. "
            "Repeated-visit and self-transition semantics remain explicit policy choices."
        )


@dataclass(frozen=True)
class OBNAnalysisMethod:
    name: str
    detector: SpotDetector
    matcher: SpotMatcher
    transition_policy: TransitionPolicy = field(
        default_factory=ConsecutiveSpotTransitionPolicy
    )

    def metadata(self) -> JsonDict:
        return {
            "name": self.name,
            "detector": self.detector.metadata(),
            "matcher": self.matcher.metadata(),
            "transition_policy": self.transition_policy.metadata(),
        }


@dataclass
class OptimizationBehaviorNetworkAnalyzer(Analyzer):
    name: str = "optimization_behavior_network"
    level: AnalyzerLevel = "experiment"
    detector: SpotDetector = field(default_factory=BestIndividualPerGenerationSpotDetector)
    matcher: SpotMatcher = field(default_factory=ExactGenotypeSpotMatcher)
    transition_policy: TransitionPolicy = field(default_factory=ConsecutiveSpotTransitionPolicy)
    method_specs: str | list[str] | None = None
    methods: list[OBNAnalysisMethod] | None = None
    observations_filename: str = "obn_observations.jsonl"
    matched_observations_filename: str = "obn_matched_observations.jsonl"
    spots_filename: str = "obn_spots.json"
    transitions_filename: str = "obn_transitions.jsonl"
    network_filename: str = "obn_network.json"
    plot_filename: str = "obn_network.png"
    html_filename: str = "obn_network.html"
    max_visualized_nodes: int = 80
    dpi: int = 140

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        raise NotImplementedError(
            "OptimizationBehaviorNetworkAnalyzer is an experiment-level analyzer."
        )

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        analysis_dir = experiment_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = analysis_dir / f"{self.name}.json"

        problem = getattr(experiment, "problem", None)
        if problem is None:
            write_metadata(metadata_path, self.skipped("Experiment does not expose a problem."))
            return

        run_dirs = completed_run_dirs(experiment_dir)
        methods = self.resolved_methods()
        method_results = []
        for method in methods:
            observations = collect_observations(run_dirs, problem, method.detector)
            if not observations:
                continue
            matched, spots = method.matcher.match(observations)
            transitions = extract_transitions(matched, method.transition_policy)
            network = aggregate_spot_network(spots, matched, transitions)
            method_results.append(
                {
                    "method": method,
                    "observations": observations,
                    "matched": matched,
                    "spots": spots,
                    "transitions": transitions,
                    "network": network,
                }
            )

        if not method_results:
            write_metadata(
                metadata_path,
                self.skipped("No spot observations were detected in completed runs."),
            )
            return

        primary = method_results[0]
        observations = primary["observations"]
        matched = primary["matched"]
        spots = primary["spots"]
        transitions = primary["transitions"]
        network = primary["network"]
        primary_method = primary["method"]

        observations_path = analysis_dir / self.observations_filename
        matched_path = analysis_dir / self.matched_observations_filename
        spots_path = analysis_dir / self.spots_filename
        transitions_path = analysis_dir / self.transitions_filename
        network_path = analysis_dir / self.network_filename
        plot_path = analysis_dir / self.plot_filename
        html_path = analysis_dir / self.html_filename

        write_jsonl(observations_path, [item.to_json() for item in observations])
        write_jsonl(matched_path, [item.to_json() for item in matched])
        write_json(spots_path, {"spots": [spot.to_json() for spot in spots]})
        write_jsonl(transitions_path, [item.to_json() for item in transitions])
        write_json(network_path, network)
        save_obn_plot(network, plot_path, max_nodes=self.max_visualized_nodes, dpi=self.dpi)

        method_payloads = []
        method_outputs = []
        for result in method_results:
            method = result["method"]
            suffix = safe_filename_suffix(method.name)
            output_prefix = f"obn_{suffix}"
            method_observations_path = analysis_dir / f"{output_prefix}_observations.jsonl"
            method_matched_path = analysis_dir / f"{output_prefix}_matched_observations.jsonl"
            method_spots_path = analysis_dir / f"{output_prefix}_spots.json"
            method_transitions_path = analysis_dir / f"{output_prefix}_transitions.jsonl"
            method_network_path = analysis_dir / f"{output_prefix}_network.json"
            write_jsonl(
                method_observations_path,
                [item.to_json() for item in result["observations"]],
            )
            write_jsonl(
                method_matched_path,
                [item.to_json() for item in result["matched"]],
            )
            write_json(
                method_spots_path,
                {"spots": [spot.to_json() for spot in result["spots"]]},
            )
            write_jsonl(
                method_transitions_path,
                [item.to_json() for item in result["transitions"]],
            )
            write_json(method_network_path, result["network"])
            method_outputs.append(
                {
                    "name": method.name,
                    "observations": str(method_observations_path.relative_to(experiment_dir)),
                    "matched_observations": str(method_matched_path.relative_to(experiment_dir)),
                    "spots": str(method_spots_path.relative_to(experiment_dir)),
                    "transitions": str(method_transitions_path.relative_to(experiment_dir)),
                    "network": str(method_network_path.relative_to(experiment_dir)),
                }
            )
            method_payloads.append(
                html_method_payload(
                    method,
                    result["observations"],
                    result["network"],
                )
            )

        write_obn_html(
            html_path,
            experiment_name=experiment_dir.name,
            experiment_settings=experiment.to_json(),
            network=network,
            detector=primary_method.detector,
            matcher=primary_method.matcher,
            transition_policy=primary_method.transition_policy,
            outputs={
                "observations": self.observations_filename,
                "matched_observations": self.matched_observations_filename,
                "spots": self.spots_filename,
                "transitions": self.transitions_filename,
                "network": self.network_filename,
                "plot": self.plot_filename,
            },
            max_visualized_nodes=self.max_visualized_nodes,
            methods=method_payloads,
        )

        write_metadata(
            metadata_path,
            {
                "status": "complete",
                "runs": len(run_dirs),
                "observations": len(observations),
                "spots": len(spots),
                "transitions": len(transitions),
                "nodes": len(network["nodes"]),
                "edges": len(network["edges"]),
                "primary_method": primary_method.name,
                "methods": [
                    {
                        "name": result["method"].name,
                        "observations": len(result["observations"]),
                        "spots": len(result["spots"]),
                        "transitions": len(result["transitions"]),
                        "nodes": len(result["network"]["nodes"]),
                        "edges": len(result["network"]["edges"]),
                        "detector": result["method"].detector.metadata(),
                        "matcher": result["method"].matcher.metadata(),
                        "transition_policy": result["method"].transition_policy.metadata(),
                    }
                    for result in method_results
                ],
                "method_outputs": method_outputs,
                "outputs": {
                    "observations": str(observations_path.relative_to(experiment_dir)),
                    "matched_observations": str(matched_path.relative_to(experiment_dir)),
                    "spots": str(spots_path.relative_to(experiment_dir)),
                    "transitions": str(transitions_path.relative_to(experiment_dir)),
                    "network": str(network_path.relative_to(experiment_dir)),
                    "plot": str(plot_path.relative_to(experiment_dir)),
                    "html": str(html_path.relative_to(experiment_dir)),
                },
                "detector": primary_method.detector.metadata(),
                "matcher": primary_method.matcher.metadata(),
                "transition_policy": primary_method.transition_policy.metadata(),
                "limitations": [
                    primary_method.detector.limitation(),
                    primary_method.matcher.limitation(),
                    primary_method.transition_policy.limitation(),
                    (
                        "This is the first vertical slice for discrete exact-match "
                        "spot networks; it is not a final methodology for continuous "
                        "or multi-objective spot semantics."
                    ),
                ],
            },
        )

    def skipped(self, reason: str) -> JsonDict:
        return {
            "status": "skipped",
            "reason": reason,
            "detector": self.detector.metadata(),
            "matcher": self.matcher.metadata(),
            "transition_policy": self.transition_policy.metadata(),
            "method_specs": self.method_specs,
        }

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data.update(
            {
                "detector": self.detector.metadata(),
                "matcher": self.matcher.metadata(),
                "transition_policy": self.transition_policy.metadata(),
                "method_specs": self.method_specs,
                "methods": [method.metadata() for method in self.resolved_methods()],
                "observations_filename": self.observations_filename,
                "matched_observations_filename": self.matched_observations_filename,
                "spots_filename": self.spots_filename,
                "transitions_filename": self.transitions_filename,
                "network_filename": self.network_filename,
                "plot_filename": self.plot_filename,
                "html_filename": self.html_filename,
                "max_visualized_nodes": self.max_visualized_nodes,
                "dpi": self.dpi,
            }
        )
        return data

    def resolved_methods(self) -> list[OBNAnalysisMethod]:
        if self.methods is not None:
            return list(self.methods)
        if self.method_specs is None:
            return [
                OBNAnalysisMethod(
                    name=method_name(
                        self.detector.metadata()["type"],
                        self.matcher.metadata()["type"],
                    ),
                    detector=self.detector,
                    matcher=self.matcher,
                    transition_policy=self.transition_policy,
                )
            ]
        specs = (
            [self.method_specs]
            if isinstance(self.method_specs, str)
            else list(self.method_specs)
        )
        if not specs:
            raise ValueError("method_specs must not be empty.")
        return [analysis_method_from_spec(spec) for spec in specs]


def population_obn_artifact(
    observations: list[SpotObservation],
    method: OBNAnalysisMethod,
    *,
    run_names: list[str] | None = None,
) -> JsonDict | None:
    """Build the reusable whole-population OBN used by metrics and fancy views."""
    if not observations:
        return None
    matcher_template = method.matcher
    if not isinstance(matcher_template, EarthMoverPopulationSpotMatcher):
        raise ValueError("The shared population OBN cache requires Earth-Mover matching.")
    threshold = suggested_initial_population_threshold(
        observations,
        population_distance=matcher_template.population_distance,
        ground_distance=matcher_template.ground_distance,
        coordinate_range=matcher_template.coordinate_range,
        sinkhorn_regularization=matcher_template.sinkhorn_regularization,
        sinkhorn_iterations=matcher_template.sinkhorn_iterations,
    )
    if threshold is None:
        threshold = 0.0
    matcher = EarthMoverPopulationSpotMatcher(
        threshold=threshold,
        candidate_limit=matcher_template.candidate_limit,
        ground_distance=matcher_template.ground_distance,
        coordinate_range=matcher_template.coordinate_range,
        population_distance=matcher_template.population_distance,
        sinkhorn_regularization=matcher_template.sinkhorn_regularization,
        sinkhorn_iterations=matcher_template.sinkhorn_iterations,
    )
    matched, spots = matcher.match(observations)
    return population_obn_artifact_from_matches(
        observations, method, matched, spots, threshold,
        matcher_metadata=matcher.metadata(), run_names=run_names,
    )


def population_obn_artifact_from_matches(
    observations: list[SpotObservation],
    method: OBNAnalysisMethod,
    matched: list[MatchedSpotObservation],
    spots: list[SpotDefinition],
    threshold: float,
    *,
    matcher_metadata: JsonDict,
    run_names: list[str] | None = None,
    variable_representative_rule: str = "online_representative_set",
    use_member_representative: bool = False,
    extra_metadata: JsonDict | None = None,
    network: JsonDict | None = None,
) -> JsonDict:
    """Assemble a portable graph artifact from an explicit spot assignment."""
    transitions = extract_transitions(matched, method.transition_policy)
    network = network or aggregate_spot_network(spots, matched, transitions)

    populations_by_spot: dict[str, list[np.ndarray]] = {
        spot.spot_id: [] for spot in spots
    }
    for item in matched:
        population = np.asarray(
            item.observation.metadata.get("population"), dtype=float
        )
        if population.ndim != 2:
            raise ValueError("Whole-population observation has an invalid shape.")
        populations_by_spot[item.spot_id].append(population)
    representatives = {}
    representative_rules = {}
    observations_by_id = {item.observation_id: item for item in observations}
    membership = {item.observation.observation_id: item.spot_id for item in matched}
    for spot in spots:
        populations = populations_by_spot[spot.spot_id]
        if not populations:
            raise ValueError("Spot has no set-valued observations.")
        if use_member_representative:
            identifier = spot.representative_observation_id
            if (identifier is None or identifier not in observations_by_id
                    or membership.get(identifier) != spot.spot_id):
                raise ValueError("A member representative requires an observation ID in its own spot.")
            representatives[spot.spot_id] = population_from_observation(
                observations_by_id[identifier]
            )
            representative_rules[spot.spot_id] = variable_representative_rule
        elif all(population.shape == populations[0].shape for population in populations):
            representatives[spot.spot_id] = np.mean(np.stack(populations), axis=0).tolist()
            representative_rules[spot.spot_id] = "elementwise_centroid_of_sorted_sets"
        else:
            # Variable-cardinality archives have no position-wise centroid.
            # The selected member is recorded in the spot definition.
            representatives[spot.spot_id] = np.asarray(
                spot.representative_state, dtype=float
            ).tolist()
            representative_rules[spot.spot_id] = variable_representative_rule

    for spot_id, population in representatives.items():
        array = np.asarray(population, dtype=float)
        if (array.ndim != 2 or 0 in array.shape or not np.all(np.isfinite(array))
                or array.shape[1] != populations_by_spot[spot_id][0].shape[1]):
            raise ValueError("Spot representatives must preserve the matrix of individuals.")

    detector_metadata = method.detector.metadata()
    objective_rows = [
        row
        for observation in observations
        for row in observation.metadata.get("objective_vectors", [])
    ]
    observed_objective_bounds = None
    if objective_rows:
        objective_matrix = np.asarray(objective_rows, dtype=float)
        if objective_matrix.ndim == 2 and np.all(np.isfinite(objective_matrix)):
            observed_objective_bounds = {
                "lower": np.min(objective_matrix, axis=0).tolist(),
                "upper": np.max(objective_matrix, axis=0).tolist(),
                "observations": int(len(objective_matrix)),
            }

    return to_jsonable({
        "schema": POPULATION_OBN_CACHE_SCHEMA,
        "method": method.name,
        "method_configuration": method.metadata(),
        "run_names": sorted(run_names or {item.run_dir for item in observations}),
        "threshold": threshold,
        "matcher": matcher_metadata,
        "spot_ids": [spot.spot_id for spot in spots],
        "flavor": detector_metadata.get("flavor", "population_genome"),
        "state_space": detector_metadata.get("state_space", "genome"),
        "state_source": detector_metadata.get("state_source", "population"),
        "observed_objective_bounds": observed_objective_bounds,
        "representative_sets": representatives,
        "population_encoding": "nested_multiset",
        # Compatibility alias for existing consumers. Variable-sized flavors
        # use an online representative rather than an arithmetic centroid.
        "centroid_populations": representatives,
        "representative_rules": representative_rules,
        "observation_spots": {
            item.observation.observation_id: item.spot_id for item in matched
        },
        "network": network,
        **(extra_metadata or {}),
    })


def load_or_build_population_obn_cache(
    cache_path: Path,
    run_dirs: list[Path],
    problem: Any,
    method: OBNAnalysisMethod,
) -> tuple[JsonDict | None, bool]:
    """Return a valid cached OBN artifact, or build and persist it once."""
    run_names = sorted(run_dir.name for run_dir in run_dirs)
    if cache_path.is_file():
        try:
            cached = read_json(cache_path)
        except (OSError, ValueError):
            cached = None
        if (
            isinstance(cached, dict)
            and cached.get("schema") == POPULATION_OBN_CACHE_SCHEMA
            and cached.get("method") == method.name
            and cached.get("method_configuration") == method.metadata()
            and cached.get("run_names") == run_names
        ):
            return cached, True
    observations = collect_observations(run_dirs, problem, method.detector)
    artifact = population_obn_artifact(
        observations, method, run_names=run_names
    )
    if artifact is not None:
        write_json(cache_path, artifact)
    return artifact, False


@dataclass
class OBNGraphMetricsAnalyzer(Analyzer):
    name: str = "obn_graph_metrics"
    level: AnalyzerLevel = "experiment"
    summary_filename: str = "obn_graph_metrics.json"
    html_filename: str = "obn_graph_metrics.html"
    cache_filename: str = POPULATION_OBN_CACHE_FILENAME
    artifact_directory: str = POPULATION_OBN_ARTIFACT_DIRECTORY
    metrics_directory: str = POPULATION_OBN_METRICS_DIRECTORY
    distance_specs: tuple[JsonDict, ...] = DEFAULT_POPULATION_DISTANCE_SPECS
    flavors: tuple[str, ...] = OBN_FLAVORS
    method_name: str | None = None
    dpi: int = 140
    compute_metrics: bool = True
    merging_rule: str = "default"
    threshold_multipliers: tuple[float, ...] | None = None
    require_saved_distances: bool = False
    internal_artifact_directory: str = "obn_internal"

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        raise NotImplementedError(
            "OBNGraphMetricsAnalyzer is an experiment-level analyzer."
        )

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        if self.threshold_multipliers is not None and self.merging_rule != "full_matrix":
            raise ValueError("Threshold factors require full-matrix merging.")
        if self.merging_rule not in ("default", "full_matrix"):
            raise ValueError(f"Unknown OBN merging rule: {self.merging_rule}")
        analysis_dir = experiment_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = analysis_dir / self.summary_filename

        problem = getattr(experiment, "problem", None)
        if problem is None:
            write_json(metadata_path, self.skipped("Experiment does not expose a problem."))
            return

        run_dirs = completed_run_dirs(experiment_dir)
        if not run_dirs:
            write_json(metadata_path, self.skipped("No completed runs were found."))
            return

        objective_count = int(getattr(problem, "objective_count", 1))
        method = self.resolved_method(objective_count)
        if (
            isinstance(method.matcher, EarthMoverPopulationSpotMatcher)
            and method.matcher.ground_distance == "normalized_l1"
        ):
            coordinate_range = float(problem.upper_bound) - float(problem.lower_bound)
            method = replace(
                method, matcher=replace(method.matcher, coordinate_range=coordinate_range)
            )
        artifact_dir = analysis_dir / self.artifact_directory
        metrics_dir = analysis_dir / self.metrics_directory
        artifact_dir.mkdir(exist_ok=True)
        if self.compute_metrics:
            metrics_dir.mkdir(exist_ok=True)
        payloads = []
        configured_flavors = (
            self.flavors if objective_count > 1 else
            tuple(flavor for flavor in self.flavors if flavor in ("population_genome", "stn_so"))
        )
        unknown_flavors = set(configured_flavors).difference((*OBN_FLAVORS, "stn_so"))
        if unknown_flavors:
            raise ValueError(f"Unknown OBN flavors: {sorted(unknown_flavors)}")
        for flavor in configured_flavors:
            if flavor in ("stn_moo", "stn_so"):
                payload = self.build_stn_artifact(
                    experiment_dir=experiment_dir,
                    run_dirs=run_dirs,
                    problem=problem,
                    objective_count=objective_count,
                    base_method=method,
                    artifact_dir=artifact_dir,
                    metrics_dir=metrics_dir,
                    single_objective=flavor == "stn_so",
                )
                if payload is not None:
                    payloads.append(payload)
                continue
            flavor_method = self.method_for_flavor(method, flavor, problem, objective_count)
            observations = collect_observations(run_dirs, problem, flavor_method.detector)
            variable_size = flavor.startswith("archive_")
            distance_specs = tuple(
                spec for spec in self.distance_specs
                if not (variable_size and str(spec["distance"]) == "earth_mover")
            )
            for spec in distance_specs:
                builder_args = dict(
                    experiment_dir=experiment_dir,
                    run_dirs=run_dirs,
                    problem=problem,
                    objective_count=objective_count,
                    method=flavor_method,
                    flavor=flavor,
                    spec=spec,
                    artifact_dir=artifact_dir,
                    metrics_dir=metrics_dir,
                    observations=observations,
                )
                if self.merging_rule == "full_matrix":
                    payloads.extend(self.build_full_matrix_flavor_artifacts(**builder_args))
                else:
                    payload = self.build_flavor_artifact(**builder_args)
                    if payload is not None:
                        payloads.append(payload)
        if not payloads:
            write_json(
                metadata_path,
                self.skipped("No set-valued spot observations were detected."),
            )
            return
        if not self.compute_metrics:
            write_json(metadata_path, {
                "schema": "alice.obn_graph_artifacts.v1",
                "status": "complete",
                "experiment": experiment_dir.name,
                "runs": len(run_dirs),
                "artifacts": payloads,
            })
            return
        # Legacy filenames point at population/genome Earth mover.
        payload = next(
            (
                item for item in payloads
                if item["artifact_id"] == "population_genome__earth_mover"
            ),
            payloads[0],
        )
        write_json(metadata_path, payload)
        description = description_metadata(problem)
        if description is not None:
            materialize_description(description, analysis_dir)
        write_obn_graph_metrics_html(
            analysis_dir / self.html_filename, payloads, description=description
        )

    def build_flavor_artifact(
        self,
        *,
        experiment_dir: Path,
        run_dirs: list[Path],
        problem: Any,
        objective_count: int,
        method: OBNAnalysisMethod,
        flavor: str,
        spec: JsonDict,
        artifact_dir: Path,
        metrics_dir: Path,
        observations: list[SpotObservation],
    ) -> JsonDict | None:
        artifact_id = str(spec["id"])
        if not artifact_id or not all(
            character.isalnum() or character in ("-", "_")
            for character in artifact_id
        ):
            raise ValueError(f"Unsafe OBN artifact id: {artifact_id}")
        matcher = replace(
            method.matcher,
            population_distance=str(spec["distance"]),
            sinkhorn_regularization=float(spec.get("regularization", 0.05)),
            sinkhorn_iterations=int(spec.get("iterations", 200)),
        )
        qualified_id = f"{flavor}__{artifact_id}"
        configured_method = replace(
            method, name=f"{method.name}:{qualified_id}", matcher=matcher
        )
        artifact_path = artifact_dir / f"{qualified_id}.json"
        run_names = sorted(run_dir.name for run_dir in run_dirs)
        artifact = None
        cache_hit = False
        if artifact_path.is_file():
            try:
                cached = read_json(artifact_path)
            except (OSError, ValueError):
                cached = None
            if (
                isinstance(cached, dict)
                and cached.get("schema") == POPULATION_OBN_CACHE_SCHEMA
                and cached.get("method") == configured_method.name
                and cached.get("method_configuration") == configured_method.metadata()
                and cached.get("run_names") == run_names
            ):
                artifact, cache_hit = cached, True
        if artifact is None:
            artifact = population_obn_artifact(
                observations, configured_method, run_names=run_names
            )
        if artifact is None:
            return None
        artifact["artifact_id"] = qualified_id
        artifact["distance_id"] = artifact_id
        artifact["label"] = (
            f"{OBN_FLAVOR_LABELS[flavor]} · {spec.get('label', artifact_id)}"
        )
        write_json(artifact_path, artifact)
        if not self.compute_metrics:
            return {
                "artifact_id": qualified_id,
                "flavor": flavor,
                "distance_id": artifact_id,
                "path": f"{self.artifact_directory}/{artifact_path.name}",
            }
        payload = self.metrics_payload(
            experiment_dir, run_dirs, configured_method, artifact,
            cache_hit, problem, objective_count, artifact_path.name,
        )
        write_json(metrics_dir / f"{qualified_id}.json", payload)
        return payload

    def build_full_matrix_flavor_artifacts(
        self,
        *,
        experiment_dir: Path,
        run_dirs: list[Path],
        problem: Any,
        objective_count: int,
        method: OBNAnalysisMethod,
        flavor: str,
        spec: JsonDict,
        artifact_dir: Path,
        metrics_dir: Path,
        observations: list[SpotObservation],
    ) -> list[JsonDict]:
        """Compute one reusable matrix and two independently saved graphs."""
        from .obn_matrix import (
            THRESHOLD_RULES,
            connected_distance_spots,
            initial_thresholds,
            observation_distance_matrix,
            scaled_initial_thresholds,
        )

        if not observations:
            return []
        distance_id = str(spec["id"])
        if not distance_id or not all(
            character.isalnum() or character in ("-", "_") for character in distance_id
        ):
            raise ValueError(f"Unsafe OBN distance id: {distance_id}")
        distance_name = str(spec["distance"])
        if distance_name == "directed_hausdorff":
            raise ValueError("Full-matrix connected components require a symmetric distance.")
        matcher_template = method.matcher
        if not isinstance(matcher_template, EarthMoverPopulationSpotMatcher):
            raise ValueError("Full-matrix OBNs require a set-distance matcher.")
        regularization = float(spec.get("regularization", 0.05))
        iterations = int(spec.get("iterations", 200))
        matrix, matrix_artifact = observation_distance_matrix(
            experiment_dir / "analysis", observations,
            flavor=flavor,
            distance_id=distance_id,
            population_distance=distance_name,
            ground_distance=matcher_template.ground_distance,
            coordinate_range=matcher_template.coordinate_range,
            sinkhorn_regularization=regularization,
            sinkhorn_iterations=iterations,
            require_existing=self.require_saved_distances,
        )
        initial_indexes = [
            index for index, observation in enumerate(observations)
            if observation.iteration == 0
        ]
        thresholds = initial_thresholds(matrix, initial_indexes, step=SUGGESTED_THRESHOLD_STEP)
        if self.threshold_multipliers is not None:
            thresholds = scaled_initial_thresholds(thresholds, self.threshold_multipliers)
        run_names = sorted(run_dir.name for run_dir in run_dirs)
        payloads = []
        for rule in thresholds:
            threshold_info = thresholds[rule]
            threshold = float(threshold_info["value"])
            qualified_id = f"{flavor}__{distance_id}__{rule}"
            matcher = replace(
                matcher_template,
                threshold=threshold,
                population_distance=distance_name,
                sinkhorn_regularization=regularization,
                sinkhorn_iterations=iterations,
            )
            configured_method = replace(
                method, name=f"{method.name}:{qualified_id}:full_matrix", matcher=matcher
            )
            matcher_metadata = {
                **matcher.metadata(),
                "clustering": "full_matrix_distance_components_v1",
                "threshold_rule": rule,
                "distance_matrix": matrix_artifact,
            }
            matched, spots, representative_ids = connected_distance_spots(
                observations, matrix, threshold
            )
            artifact = population_obn_artifact_from_matches(
                observations, configured_method, matched, spots, threshold,
                matcher_metadata=matcher_metadata,
                run_names=run_names,
                variable_representative_rule="distance_medoid_of_component",
                use_member_representative=True,
                extra_metadata={
                    "merging_rule": "full_matrix",
                    "threshold_rule": rule,
                    "threshold_calibration": threshold_info,
                    "distance_matrix": matrix_artifact,
                    "representative_observation_ids": representative_ids,
                },
            )
            artifact["method_configuration"]["matcher"] = matcher_metadata
            artifact["artifact_id"] = qualified_id
            artifact["distance_id"] = distance_id
            artifact["label"] = (
                f"{OBN_FLAVOR_LABELS[flavor]} · {spec.get('label', distance_id)} · {rule}"
            )
            artifact["internal_parent_spot"], artifact["internal_views"] = (
                self.build_internal_full_matrix_artifacts(
                    experiment_dir=experiment_dir,
                    observations=observations,
                    matrix=matrix,
                    matrix_artifact=matrix_artifact,
                    parent_artifact=artifact,
                    method=configured_method,
                    matcher=matcher,
                )
            )
            artifact_path = artifact_dir / f"{qualified_id}.json"
            if artifact_path.exists() and read_json(artifact_path) == artifact:
                pass
            else:
                write_json(artifact_path, artifact)
            if not self.compute_metrics:
                payloads.append({
                    "artifact_id": qualified_id,
                    "flavor": flavor,
                    "distance_id": distance_id,
                    "threshold_rule": rule,
                    "path": f"{self.artifact_directory}/{artifact_path.name}",
                })
                continue
            payload = self.metrics_payload(
                experiment_dir, run_dirs, configured_method, artifact,
                False, problem, objective_count, artifact_path.name,
            )
            write_json(metrics_dir / f"{qualified_id}.json", payload)
            payloads.append(payload)
        return payloads

    def build_internal_full_matrix_artifacts(
        self,
        *,
        experiment_dir: Path,
        observations: list[SpotObservation],
        matrix: np.ndarray,
        matrix_artifact: str,
        parent_artifact: JsonDict,
        method: OBNAnalysisMethod,
        matcher: EarthMoverPopulationSpotMatcher,
    ) -> tuple[str, list[JsonDict]]:
        """Refine the most merged parent spot, reusing its matrix sub-block."""
        from .obn_matrix import (
            THRESHOLD_RULES,
            connected_distance_spots,
            initial_thresholds,
            internal_entry_indexes,
            internal_spot_network,
        )

        parent_nodes = parent_artifact["network"]["nodes"]
        selected = min(
            parent_nodes,
            key=lambda item: (
                -int(item["w_merged"]), -int(item["observation_count"]), str(item["id"])
            ),
        )
        parent_spot = str(selected["id"])
        member_indexes = [
            index for index, observation in enumerate(observations)
            if parent_artifact["observation_spots"][observation.observation_id] == parent_spot
        ]
        members = [observations[index] for index in member_indexes]
        submatrix = np.asarray(matrix[np.ix_(member_indexes, member_indexes)])
        entry_indexes = internal_entry_indexes(observations, member_indexes)
        local_by_global = {global_index: local for local, global_index in enumerate(member_indexes)}
        local_entries = [local_by_global[index] for index in entry_indexes]
        thresholds = initial_thresholds(
            submatrix, local_entries, step=SUGGESTED_THRESHOLD_STEP
        )
        output_dir = experiment_dir / "analysis" / self.internal_artifact_directory
        output_dir.mkdir(exist_ok=True)
        outputs = []
        for rule in THRESHOLD_RULES:
            raw_threshold = float(thresholds[rule]["value"])
            parent_threshold = float(parent_artifact["threshold"])
            refinement_cap = parent_threshold / 2.0
            threshold = min(raw_threshold, refinement_cap)
            threshold_info = {
                **thresholds[rule],
                "raw_value": raw_threshold,
                "value": threshold,
                "parent_threshold": parent_threshold,
                "refinement_cap": refinement_cap,
                "refinement_cap_rule": "at_most_half_parent_threshold",
                "strict_refinement_possible": parent_threshold > 0.0,
            }
            matched, spots, representative_ids = connected_distance_spots(
                members, submatrix, threshold
            )
            network = internal_spot_network(observations, matched, spots)
            internal_id = f"{parent_artifact['artifact_id']}__internal__{rule}"
            internal_matcher = replace(matcher, threshold=threshold)
            matcher_metadata = {
                **internal_matcher.metadata(),
                "clustering": "full_matrix_distance_components_v1",
                "threshold_rule": rule,
                "distance_matrix": matrix_artifact,
                "initial_observation_definition": "run_starts_and_entries_from_outside_parent_spot",
            }
            internal_method = replace(
                method, name=f"{method.name}:internal:{parent_spot}:{rule}",
                matcher=internal_matcher,
            )
            artifact = population_obn_artifact_from_matches(
                members, internal_method, matched, spots, threshold,
                matcher_metadata=matcher_metadata,
                run_names=sorted({item.run_dir for item in members}),
                variable_representative_rule="distance_medoid_of_component",
                use_member_representative=True,
                network=network,
                extra_metadata={
                    "schema": "alice.obn_internal.v1",
                    "merging_rule": "full_matrix",
                    "threshold_rule": rule,
                    "threshold_calibration": threshold_info,
                    "distance_matrix": matrix_artifact,
                    "representative_observation_ids": representative_ids,
                    "parent_artifact": (
                        f"{self.artifact_directory}/{parent_artifact['artifact_id']}.json"
                    ),
                    "parent_spot_id": parent_spot,
                    "parent_w_merged": int(selected["w_merged"]),
                    "parent_observation_count": len(members),
                    "entry_observation_ids": [
                        observations[index].observation_id for index in entry_indexes
                    ],
                    "member_observation_ids": [item.observation_id for item in members],
                },
            )
            artifact["method_configuration"]["matcher"] = matcher_metadata
            artifact["artifact_id"] = internal_id
            artifact["distance_id"] = str(parent_artifact["distance_id"])
            artifact["label"] = (
                f"Internal OBN · {parent_artifact['label']} · {parent_spot} · {rule}"
            )
            target = output_dir / f"{internal_id}.json"
            if not target.exists() or read_json(target) != artifact:
                write_json(target, artifact)
            outputs.append({
                "threshold_rule": rule,
                "path": f"{self.internal_artifact_directory}/{target.name}",
            })
        return parent_spot, outputs

    def build_stn_artifact(
        self,
        *,
        experiment_dir: Path,
        run_dirs: list[Path],
        problem: Any,
        objective_count: int,
        base_method: OBNAnalysisMethod,
        artifact_dir: Path,
        metrics_dir: Path,
        single_objective: bool = False,
    ) -> JsonDict | None:
        if single_objective != (objective_count == 1):
            raise ValueError("The STN flavor must match the problem's objective count.")
        qualified_id = (
            "stn_so__best_individual" if single_objective else
            "stn_moo__weighted_tchebycheff"
        )
        artifact_path = artifact_dir / f"{qualified_id}.json"
        run_names = sorted(run_dir.name for run_dir in run_dirs)
        configuration = {
            "type": "lavinas_aranha_ochoa_2022_stn_moo",
            "citation_doi": "10.1007/978-3-031-02462-7_15",
            "reference_implementation": "https://github.com/gabro8a/STNs-MOEA",
            "weight_vector_count": 5,
            "scalarization": "weighted_tchebycheff",
            "candidate_selection": "nondominated_fronts_until_at_least_vector_count",
            "decision_location_precision": 0.001,
            "graph_combination": "union_of_weight_vector_trajectory_graphs",
        }
        if single_objective:
            configuration = {
                "type": "single_objective_best_individual_stn",
                "candidate_selection": "best_current_individual_latest_tie",
                "decision_location_precision": 0.001,
                "graph_combination": "union_of_run_trajectory_graphs",
            }
        artifact = None
        cache_hit = False
        if artifact_path.is_file():
            try:
                cached = read_json(artifact_path)
            except (OSError, ValueError):
                cached = None
            if (
                isinstance(cached, dict)
                and cached.get("schema") == POPULATION_OBN_CACHE_SCHEMA
                and cached.get("method_configuration") == configuration
                and cached.get("run_names") == run_names
            ):
                artifact, cache_hit = cached, True
        if artifact is None:
            artifact = stn_moo_artifact(
                run_dirs,
                problem,
                weight_vector_count=1 if single_objective else 5,
                location_precision=0.001,
            )
        if artifact is None:
            return None
        artifact.update({
            "artifact_id": qualified_id,
            "distance_id": "best_individual" if single_objective else "weighted_tchebycheff",
            "label": (
                OBN_FLAVOR_LABELS["stn_so"] if single_objective else
                f"{OBN_FLAVOR_LABELS['stn_moo']} · Weighted Tchebycheff"
            ),
            "method_configuration": configuration,
            "run_names": run_names,
        })
        write_json(artifact_path, artifact)
        if not self.compute_metrics:
            return {
                "artifact_id": qualified_id,
                "flavor": "stn_so" if single_objective else "stn_moo",
                "distance_id": artifact["distance_id"],
                "path": f"{self.artifact_directory}/{artifact_path.name}",
            }
        configured_method = replace(
            base_method, name=(
                "stn_so/best_individual" if single_objective else
                "stn_moo/lavinas_aranha_ochoa_2022"
            )
        )
        payload = self.metrics_payload(
            experiment_dir, run_dirs, configured_method, artifact,
            cache_hit, problem, objective_count, artifact_path.name,
        )
        write_json(metrics_dir / f"{qualified_id}.json", payload)
        return payload

    def method_for_flavor(
        self,
        base_method: OBNAnalysisMethod,
        flavor: str,
        problem: Any,
        objective_count: int,
    ) -> OBNAnalysisMethod:
        if objective_count <= 1:
            return base_method
        matcher = base_method.matcher
        if not isinstance(matcher, EarthMoverPopulationSpotMatcher):
            raise ValueError("OBN flavors require a population-distance matcher.")
        if flavor.endswith("_objective"):
            bounds = fixed_objective_bounds(problem, objective_count)
            coordinate_range = (
                float(np.max(bounds[1] - bounds[0])) if bounds is not None else 1.0
            )
            matcher = replace(
                matcher,
                ground_distance="normalized_l1",
                coordinate_range=coordinate_range,
            )
        return OBNAnalysisMethod(
            name=f"multi_objective_set/{flavor}",
            detector=MultiObjectiveSetSpotDetector(flavor=flavor),
            matcher=matcher,
            transition_policy=base_method.transition_policy,
        )

    def metrics_payload(
        self, experiment_dir: Path, run_dirs: list[Path], method: OBNAnalysisMethod,
        artifact: JsonDict, cache_hit: bool, problem: Any, objective_count: int,
        artifact_filename: str,
    ) -> JsonDict:
        suggested_threshold = float(artifact["threshold"])
        network = artifact["network"]
        minimize = artifact.get("flavor") != "stn_so" and objective_count == 1 and all(
            getattr(problem, "objectives_minimize", [True])
        )
        metrics = graph_metrics_from_network(network, minimize=minimize)
        table_rows = [
            {
                "metric": metric_name,
                "displayed_graph": metrics.get(metric_name),
                "default_graph": metrics.get(metric_name),
            }
            for metric_name in GRAPH_METRIC_NAMES
        ]
        return none_for_nan(
            {
                "schema": "alice.obn_graph_metrics.v3",
                "status": "complete",
                "experiment": experiment_dir.name,
                "artifact_id": artifact.get("artifact_id", Path(artifact_filename).stem),
                "artifact_label": artifact.get("label", Path(artifact_filename).stem),
                "flavor": artifact.get("flavor", "population_genome"),
                "flavor_label": OBN_FLAVOR_LABELS.get(
                    str(artifact.get("flavor", "population_genome")),
                    str(artifact.get("flavor", "population_genome")),
                ),
                "distance_id": artifact.get("distance_id", "earth_mover"),
                "obn_artifact": f"{self.artifact_directory}/{artifact_filename}",
                "method": method.name,
                "threshold": suggested_threshold,
                "threshold_basis": (
                    "Not applicable: the standard STN baseline maps representative "
                    "solutions to fixed decision-space locations."
                    if artifact.get("flavor") in ("stn_moo", "stn_so") else
                    "Same suggested threshold used by the interactive OBN: "
                    "minimum pairwise configured distance among generation-0 set-valued "
                    "observations, rounded down to the nearest slider step."
                ),
                "runs": len(run_dirs),
                "shared_obn_cache": f"{self.artifact_directory}/{artifact_filename}",
                "shared_obn_cache_hit": cache_hit,
                "metric_definitions_source": (
                    "help/create_LON.R:compute_metrics_ppsn"
                ),
                "displayed_graph": {
                    "label": "Initial displayed graph",
                    "method": method.name,
                    "threshold": suggested_threshold,
                    "metrics": metrics,
                },
                "default_graph": {
                    "label": str(artifact.get("label", "Population-distance graph")),
                    "method": method.name,
                    "threshold": suggested_threshold,
                    "metrics": metrics,
                },
                "rows": table_rows,
                "outputs": {
                    "html": self.html_filename,
                    "json": self.summary_filename,
                },
            }
        )

    def resolved_method(self, objective_count: int) -> OBNAnalysisMethod:
        if self.method_name is not None:
            return analysis_method_from_spec(self.method_name)
        if objective_count > 1:
            return analysis_method_from_spec(
                "multi_objective_whole_population_genome/earths_mover_closeness"
            )
        return analysis_method_from_spec(
            "whole_population_genome/earths_mover_closeness"
        )

    def skipped(self, reason: str) -> JsonDict:
        return {
            "status": "skipped",
            "reason": reason,
            "method_name": self.method_name,
        }

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data.update(
            {
                "summary_filename": self.summary_filename,
                "html_filename": self.html_filename,
                "cache_filename": self.cache_filename,
                "artifact_directory": self.artifact_directory,
                "metrics_directory": self.metrics_directory,
                "distance_specs": self.distance_specs,
                "flavors": self.flavors,
                "method_name": self.method_name,
                "dpi": self.dpi,
                "compute_metrics": self.compute_metrics,
                "merging_rule": self.merging_rule,
                "threshold_multipliers": self.threshold_multipliers,
                "require_saved_distances": self.require_saved_distances,
                "internal_artifact_directory": self.internal_artifact_directory,
            }
        )
        return data


@dataclass
class OBNGraphArtifactsAnalyzer(OBNGraphMetricsAnalyzer):
    """Save the five graph flavors without computing metric reports."""

    name: str = "obn_graph_artifacts"
    summary_filename: str = "obn_graphs.json"
    compute_metrics: bool = False


def stn_moo_artifact(
    run_dirs: list[Path],
    problem: Any,
    *,
    weight_vector_count: int = 5,
    location_precision: float = 0.001,
) -> JsonDict | None:
    """Construct MOO decomposition or a single-objective best-individual STN."""
    objective_count = int(getattr(problem, "objective_count", 1))
    single_objective = objective_count == 1
    directions = list(getattr(
        problem, "objectives_minimize", [bool(getattr(problem, "minimize", True))]
        if single_objective else [True] * objective_count,
    ))
    weights = (
        np.ones((1, 1), dtype=float) if single_objective else
        stn_uniform_weight_vectors(objective_count, weight_vector_count)
    )
    run_steps: list[tuple[Path, JsonDict, list[tuple[JsonDict, list[list[float]], np.ndarray]]]] = []
    all_comparable = []
    for run_dir in run_dirs:
        status = read_json(run_dir / "status.json")
        prepared = []
        for step in load_trace_steps(run_dir / "trace.jsonl"):
            solutions = [
                np.asarray(solution, dtype=float).reshape(-1).tolist()
                for solution in (step.get("current_solutions") or [])
            ]
            if not solutions:
                continue
            objectives = evaluate_objective_matrix(solutions, problem, objective_count)
            if len(objectives) != len(solutions):
                continue
            prepared.append((step, solutions, objectives))
            all_comparable.append(comparable_objective_values(objectives, directions))
        run_steps.append((run_dir, status, prepared))
    if not all_comparable:
        return None
    ideal = np.min(np.vstack(all_comparable), axis=0)

    node_data: dict[tuple[int, ...], JsonDict] = {}
    edge_data: dict[tuple[tuple[int, ...], tuple[int, ...]], JsonDict] = {}
    trajectories = 0
    for run_dir, status, prepared in run_steps:
        previous_by_vector: dict[int, tuple[int, ...]] = {}
        for sequence_index, (step, solutions, objectives) in enumerate(prepared):
            candidate_indexes = (
                list(range(len(objectives))) if single_objective else
                stn_candidate_indexes(objectives, directions, len(weights))
            )
            candidate_values = comparable_objective_values(
                objectives[candidate_indexes], directions
            )
            for vector_index, weight in enumerate(weights):
                effective_weight = np.where(weight > 0.0, weight, 1e-6)
                scalar = np.max(
                    effective_weight * np.abs(candidate_values - ideal), axis=1
                )
                best = np.flatnonzero(np.isclose(scalar, np.min(scalar), rtol=1e-12, atol=1e-15))
                # The publication resolves ties in favor of the newest candidate.
                selected_index = candidate_indexes[int(best[-1])]
                solution = solutions[selected_index]
                objective = objectives[selected_index]
                location = stn_decision_location(solution, problem, location_precision)
                vector_name = f"V{vector_index + 1}"
                node = node_data.setdefault(location, {
                    "visits": 0,
                    "first_iteration": int(step["iteration"]),
                    "runs": set(),
                    "vectors": set(),
                    "starts": 0,
                    "ends": 0,
                    "terminal_runs": set(),
                    "merged": 0,
                    "solutions": [],
                    "objectives": [],
                })
                node["visits"] += 1
                node["first_iteration"] = min(node["first_iteration"], int(step["iteration"]))
                node["runs"].add(run_dir.name)
                node["vectors"].add(vector_name)
                node["solutions"].append(solution)
                node["objectives"].append(objective.tolist())
                if sequence_index == 0:
                    node["starts"] += 1
                    trajectories += 1
                if sequence_index == len(prepared) - 1:
                    node["ends"] += 1
                    node["terminal_runs"].add(run_dir.name)

                previous = previous_by_vector.get(vector_index)
                if previous is not None:
                    if previous == location:
                        node["merged"] += 1
                    else:
                        edge = edge_data.setdefault((previous, location), {
                            "events": 0, "runs": set(), "vectors": set(),
                        })
                        edge["events"] += 1
                        edge["runs"].add(run_dir.name)
                        edge["vectors"].add(vector_name)
                previous_by_vector[vector_index] = location

    ordered_locations = sorted(node_data)
    spot_id = {location: f"stn-{index + 1:06d}" for index, location in enumerate(ordered_locations)}
    representative_sets = {}
    representative_rules = {}
    nodes = []
    for location in ordered_locations:
        item = node_data[location]
        identifier = spot_id[location]
        representative_sets[identifier] = [item["solutions"][0]]
        representative_rules[identifier] = "first_representative_solution_in_location"
        qualities = [
            objective_set_quality(np.asarray([values]), directions, problem)
            for values in item["objectives"]
        ]
        nodes.append({
            "id": identifier,
            "location": list(location),
            "observation_count": int(item["visits"]),
            "first_iteration": int(item["first_iteration"]),
            "run_discovery_count": len(item["runs"]),
            "vector_count": len(item["vectors"]),
            "vectors": sorted(item["vectors"]),
            "start_trajectory_count": int(item["starts"]),
            "end_trajectory_count": int(item["ends"]),
            "terminal_run_count": len(item["terminal_runs"]),
            "w_stop": int(item["ends"]),
            "w_leave": 0,
            "w_merged": int(item["merged"]),
            "objective": summarize_values(qualities),
        })
    node_by_id = {node["id"]: node for node in nodes}
    edges = []
    leaving: dict[str, set[tuple[str, str]]] = {node["id"]: set() for node in nodes}
    for (source_location, target_location), item in sorted(edge_data.items()):
        source = spot_id[source_location]
        target = spot_id[target_location]
        vectors = sorted(item["vectors"])
        edges.append({
            "source": source,
            "target": target,
            "event_count": int(item["events"]),
            "run_count": len(item["runs"]),
            "vector_count": len(vectors),
            "vectors": vectors,
        })
        for vector in vectors:
            leaving[source].add((vector, target))
    for identifier, values in leaving.items():
        node_by_id[identifier]["w_leave"] = len(values)

    ground_distance = (
        "normalized_hamming"
        if getattr(problem, "variable_type", None) == "binary"
        else "normalized_l1"
    )
    coordinate_range = (
        1.0 if ground_distance == "normalized_hamming"
        else float(problem.upper_bound) - float(problem.lower_bound)
    )
    return to_jsonable({
        "schema": POPULATION_OBN_CACHE_SCHEMA,
        "method": (
            "stn_so/best_individual" if single_objective else
            "stn_moo/lavinas_aranha_ochoa_2022"
        ),
        **({} if single_objective else {"citation_doi": "10.1007/978-3-031-02462-7_15"}),
        "flavor": "stn_so" if single_objective else "stn_moo",
        "state_space": "genome",
        "state_source": (
            "best_current_individual" if single_objective else
            "decomposition_representative_solutions"
        ),
        "threshold": 0.0,
        "matcher": {
            "type": "stn_single_objective" if single_objective else "stn_moo_decomposition",
            "population_distance": "not_applicable" if single_objective else "centroid",
            "ground_distance": ground_distance,
            "coordinate_range": coordinate_range,
            "location_precision": location_precision,
        },
        "weight_vectors": weights.tolist(),
        "ideal_point_comparable_objectives": ideal.tolist(),
        "spot_ids": [spot_id[location] for location in ordered_locations],
        "representative_sets": representative_sets,
        "centroid_populations": representative_sets,
        "representative_rules": representative_rules,
        "network": {
            "nodes": nodes,
            "edges": edges,
            "statistics": {
                "runs": len(run_dirs),
                "trajectories": trajectories,
                "weight_vectors": len(weights),
                "matched_observations": int(sum(node["observation_count"] for node in nodes)),
                "transition_events": int(sum(edge["event_count"] for edge in edges)),
                "spots": len(nodes),
                "edges": len(edges),
                "shared_vector_nodes": sum(node["vector_count"] > 1 for node in nodes),
            },
            "semantics": {
                "model": (
                    "Graph union of one best-individual trajectory per optimizer run."
                    if single_objective else
                    "Graph union of one single-objective STN per weight vector."
                ),
                "w_stop": (
                    "Number of optimizer runs ending at this location."
                    if single_objective else
                    "Number of weight-vector trajectories ending at this location."
                ),
                "w_leave": (
                    "Number of distinct target locations reached from here."
                    if single_objective else
                    "Number of distinct vector/target pairs leaving this location."
                ),
                "w_merged": "Number of adjacent trajectory steps remaining in this location.",
            },
        },
    })


def stn_uniform_weight_vectors(objective_count: int, count: int = 5) -> np.ndarray:
    """Return a deterministic, uniformly spread set of simplex weight vectors."""
    if objective_count == 2:
        values = np.linspace(0.0, 1.0, count)
        return np.column_stack([values, values[::-1]])
    from pymoo.util.ref_dirs import get_reference_directions

    return np.asarray(
        get_reference_directions("energy", objective_count, count, seed=1),
        dtype=float,
    )


def stn_candidate_indexes(
    objectives: np.ndarray,
    objectives_minimize: list[bool],
    minimum_count: int,
) -> list[int]:
    """Add successive nondominated fronts until enough STN candidates exist."""
    remaining = list(range(len(objectives)))
    selected: list[int] = []
    while remaining and len(selected) < minimum_count:
        matrix = objectives[remaining]
        mask = pareto_front_mask(matrix, objectives_minimize)
        front = [index for index, keep in zip(remaining, mask) if keep]
        selected.extend(front)
        front_set = set(front)
        remaining = [index for index in remaining if index not in front_set]
    return selected


def stn_decision_location(
    solution: list[float], problem: Any, precision: float = 0.001
) -> tuple[int, ...]:
    """Map a decision vector to the paper's fixed-precision hypercube location."""
    values = np.asarray(solution, dtype=float)
    if getattr(problem, "variable_type", None) == "binary":
        return tuple(int(value >= 0.5) for value in values)
    lower = np.asarray(getattr(problem, "lower_bound", 0.0), dtype=float)
    upper = np.asarray(getattr(problem, "upper_bound", 1.0), dtype=float)
    span = np.where(upper > lower, upper - lower, 1.0)
    normalized = np.clip((values - lower) / span, 0.0, 1.0)
    return tuple(np.rint(normalized / precision).astype(int).tolist())


def collect_observations(
    run_dirs: list[Path],
    problem: Any,
    detector: SpotDetector,
) -> list[SpotObservation]:
    observations: list[SpotObservation] = []
    for run_dir in run_dirs:
        steps = load_trace_steps(run_dir / "trace.jsonl")
        status = read_json(run_dir / "status.json")
        observations.extend(detector.detect(steps, problem, run_dir, status))
    return observations


def method_name(detector_type: str, matcher_type: str) -> str:
    if matcher_type == "exact_genotype":
        matcher_type = "exact_match"
    if matcher_type == "earth_mover_population":
        matcher_type = "earths_mover_closeness"
    return f"{detector_type}/{matcher_type}"


def analysis_method_from_spec(spec: str) -> OBNAnalysisMethod:
    if spec == "best_individual_per_generation/exact_match":
        return OBNAnalysisMethod(
            name=spec,
            detector=BestIndividualPerGenerationSpotDetector(),
            matcher=ExactGenotypeSpotMatcher(),
        )
    if spec == "multi_objective_hv_best_per_generation/exact_match":
        return OBNAnalysisMethod(
            name=spec,
            detector=MultiObjectiveHypervolumeBestSpotDetector(),
            matcher=ExactGenotypeSpotMatcher(),
        )
    if spec == "whole_population_genome/earths_mover_closeness":
        return OBNAnalysisMethod(
            name=spec,
            detector=WholePopulationGenomeSpotDetector(),
            matcher=EarthMoverPopulationSpotMatcher(),
        )
    if spec == "whole_population_genome/earths_mover_continuous":
        return OBNAnalysisMethod(
            name=spec,
            detector=WholePopulationGenomeSpotDetector(),
            matcher=EarthMoverPopulationSpotMatcher(
                ground_distance="normalized_l1", coordinate_range=2.0
            ),
        )
    if spec == "multi_objective_whole_population_genome/earths_mover_closeness":
        return OBNAnalysisMethod(
            name=spec,
            detector=MultiObjectiveWholePopulationGenomeSpotDetector(),
            matcher=EarthMoverPopulationSpotMatcher(),
        )
    if spec == "multi_objective_whole_population_genome/earths_mover_continuous":
        return OBNAnalysisMethod(
            name=spec,
            detector=MultiObjectiveWholePopulationGenomeSpotDetector(),
            matcher=EarthMoverPopulationSpotMatcher(
                ground_distance="normalized_l1", coordinate_range=2.0
            ),
        )
    raise ValueError(
        "Unknown OBN method spec. Supported values are "
        "'best_individual_per_generation/exact_match', "
        "'multi_objective_hv_best_per_generation/exact_match', "
        "'whole_population_genome/earths_mover_closeness', "
        "'whole_population_genome/earths_mover_continuous', and "
        "'multi_objective_whole_population_genome/earths_mover_closeness', and "
        "'multi_objective_whole_population_genome/earths_mover_continuous'."
    )


def sorted_population(solutions: list[Any]) -> list[list[float]]:
    population = []
    for solution in solutions:
        try:
            genome = np.asarray(solution).reshape(-1)
        except (TypeError, ValueError):
            continue
        values = [int(value) if float(value).is_integer() else float(value) for value in genome]
        population.append(values)
    return sorted(population, key=lambda genome: tuple(genome))


def population_from_observation(observation: SpotObservation) -> list[list[float]]:
    population = observation.metadata.get("population")
    if population is None:
        population = observation.state
    array = np.asarray(population)
    # Explicit compatibility for historical flattened observations only.
    if array.ndim == 1:
        size = int(observation.metadata["population_size"])
        dimension = int(observation.metadata["genome_length"])
        if size <= 0 or dimension <= 0 or array.size != size * dimension:
            raise ValueError("Invalid historical flattened population dimensions.")
        array = array.reshape(size, dimension)
    if array.ndim != 2 or 0 in array.shape or not np.all(np.isfinite(array)):
        raise ValueError("Population observations require a nonempty finite matrix of individuals.")
    return array.tolist()


def population_distance_between_observations(
    first: SpotObservation,
    second: SpotObservation,
    cache: dict[tuple[str, str], float] | None = None,
    *,
    population_distance: str = "earth_mover",
    ground_distance: str = "normalized_hamming",
    coordinate_range: float = 1.0,
    sinkhorn_regularization: float = 0.05,
    sinkhorn_iterations: int = 200,
    prepared_populations: dict[str, np.ndarray] | None = None,
) -> float:
    if first.state == second.state:
        return 0.0
    first_key = first.observation_id
    second_key = second.observation_id
    key = (first_key, second_key)
    if population_distance != "directed_hausdorff" and second_key < first_key:
        key = (second_key, first_key)
    if cache is not None and key in cache:
        return cache[key]
    distance = population_distance_value(
        (prepared_populations[first_key] if prepared_populations is not None
         else population_from_observation(first)),
        (prepared_populations[second_key] if prepared_populations is not None
         else population_from_observation(second)),
        population_distance=population_distance,
        ground_distance=ground_distance,
        coordinate_range=coordinate_range,
        sinkhorn_regularization=sinkhorn_regularization,
        sinkhorn_iterations=sinkhorn_iterations,
    )
    if cache is not None:
        cache[key] = distance
    return distance


def population_emd_between_observations(*args: Any, **kwargs: Any) -> float:
    """Backward-compatible spelling for exact Earth-mover distance."""
    kwargs["population_distance"] = "earth_mover"
    return population_distance_between_observations(*args, **kwargs)


def population_distance_candidates(
    observation: SpotObservation,
    representatives: list[SpotObservation],
    candidate_limit: int,
    centroid_cache: dict[str, list[float]],
    *,
    coordinate_range: float = 1.0,
) -> list[tuple[int, float]]:
    if candidate_limit <= 0 or len(representatives) <= candidate_limit:
        limit = len(representatives)
    else:
        limit = candidate_limit
    observation_centroid = population_centroid_for_observation(
        observation,
        centroid_cache,
    )
    ranked = []
    for index, representative in enumerate(representatives):
        representative_centroid = population_centroid_for_observation(
            representative,
            centroid_cache,
        )
        ranked.append(
            (
                index,
                centroid_l1_distance(observation_centroid, representative_centroid)
                / coordinate_range,
            )
        )
    return sorted(ranked, key=lambda item: (item[1], item[0]))[:limit]


def population_centroid_for_observation(
    observation: SpotObservation,
    centroid_cache: dict[str, list[float]],
) -> list[float]:
    key = observation.observation_id
    centroid = centroid_cache.get(key)
    if centroid is None:
        centroid = population_centroid(population_from_observation(observation))
        centroid_cache[key] = centroid
    return centroid


def population_centroid(population: list[list[float]] | np.ndarray) -> list[float]:
    if len(population) == 0:
        return []
    width = len(population[0])
    return [
        sum(float(individual[index]) for individual in population) / len(population)
        for index in range(width)
    ]


def centroid_l1_distance(first: list[float], second: list[float]) -> float:
    if len(first) != len(second):
        return float("inf")
    if not first:
        return 0.0
    return sum(abs(left - right) for left, right in zip(first, second)) / float(len(first))


def population_earth_mover_distance(
    first: list[list[float]] | np.ndarray,
    second: list[list[float]] | np.ndarray,
    *,
    ground_distance: str = "normalized_hamming",
    coordinate_range: float = 1.0,
) -> float:
    if len(first) != len(second):
        raise ValueError("Population EMD currently requires equal population sizes.")
    if len(first) == 0:
        return 0.0
    costs = population_ground_cost_matrix(
        first, second, ground_distance=ground_distance,
        coordinate_range=coordinate_range,
    )
    return minimum_assignment_cost(costs) / float(len(first))


def population_ground_cost_matrix(
    first: list[list[float]] | np.ndarray,
    second: list[list[float]] | np.ndarray, *,
    ground_distance: str, coordinate_range: float,
) -> np.ndarray:
    """Compute the shared individual-level cost matrix in SciPy's compiled code."""
    left = np.asarray(first, dtype=float)
    right = np.asarray(second, dtype=float)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("Genomes must have the same length.")
    if ground_distance not in ("normalized_hamming", "normalized_l1") or (
        ground_distance == "normalized_l1" and coordinate_range <= 0
    ):
        raise ValueError("Unsupported population ground distance or coordinate range.")
    if left.shape[1] == 0:
        return np.zeros((len(first), len(second)), dtype=float)
    if ground_distance == "normalized_hamming":
        return cdist(left, right, metric="hamming")
    return cdist(left, right, metric="cityblock") / (
        left.shape[1] * coordinate_range
    )


POPULATION_DISTANCE_NAMES = (
    "earth_mover", "minimum_pairwise", "centroid", "symmetric_chamfer",
    "symmetric_hausdorff", "sinkhorn",
    # Legacy saved artifacts remain readable, but new configurations do not
    # expose this asymmetric predecessor of symmetric Hausdorff.
    "directed_hausdorff",
)


def population_distance_value(
    first: list[list[float]] | np.ndarray,
    second: list[list[float]] | np.ndarray, *,
    population_distance: str = "earth_mover",
    ground_distance: str = "normalized_hamming",
    coordinate_range: float = 1.0,
    sinkhorn_regularization: float = 0.05,
    sinkhorn_iterations: int = 200,
) -> float:
    """Distance between two populations with uniform individual weights."""
    if len(first) == 0 and len(second) == 0:
        return 0.0
    if len(first) == 0 or len(second) == 0:
        raise ValueError("Population distances require two non-empty populations.")
    if ground_distance not in ("normalized_hamming", "normalized_l1") or (
        ground_distance == "normalized_l1" and coordinate_range <= 0
    ):
        raise ValueError("Unsupported population ground distance or coordinate range.")
    if population_distance == "earth_mover":
        return population_earth_mover_distance(
            first, second, ground_distance=ground_distance,
            coordinate_range=coordinate_range,
        )
    if population_distance == "centroid":
        return centroid_l1_distance(
            population_centroid(first), population_centroid(second)
        ) / coordinate_range
    costs = population_ground_cost_matrix(
        first, second, ground_distance=ground_distance,
        coordinate_range=coordinate_range,
    )
    if population_distance == "minimum_pairwise":
        return float(np.min(costs))
    if population_distance == "sinkhorn":
        if sinkhorn_regularization <= 0 or sinkhorn_iterations <= 0:
            raise ValueError("Sinkhorn regularization and iterations must be positive.")
        kernel = np.maximum(
            np.exp(-costs / sinkhorn_regularization), np.finfo(float).tiny
        )
        left_mass = np.full(len(first), 1.0 / len(first))
        right_mass = np.full(len(second), 1.0 / len(second))
        u, v = np.ones(len(first)), np.ones(len(second))
        for _ in range(sinkhorn_iterations):
            old_u = u.copy()
            u = left_mass / np.maximum(kernel @ v, np.finfo(float).tiny)
            v = right_mass / np.maximum(kernel.T @ u, np.finfo(float).tiny)
            if np.max(np.abs(u - old_u)) < 1e-10:
                break
        return float(np.sum((u[:, None] * kernel * v[None, :]) * costs))
    forward = np.min(costs, axis=1)
    if population_distance == "directed_hausdorff":
        return float(np.max(forward))
    if population_distance in ("symmetric_hausdorff", "symmetric_chamfer"):
        reverse = np.min(costs, axis=0)
        if population_distance == "symmetric_hausdorff":
            return float(max(np.max(forward), np.max(reverse)))
        return float(0.5 * (np.mean(forward) + np.mean(reverse)))
    raise ValueError(f"Unsupported population distance: {population_distance}")


def normalized_hamming_distance(first: list[float], second: list[float]) -> float:
    if len(first) != len(second):
        raise ValueError("Genomes must have the same length.")
    if not first:
        return 0.0
    return sum(1 for left, right in zip(first, second) if left != right) / float(len(first))


def minimum_assignment_cost(cost_matrix: list[list[float]] | np.ndarray) -> float:
    """Minimum cost of a square assignment, solved by SciPy."""
    costs = np.asarray(cost_matrix, dtype=float)
    if costs.shape == (0,):
        return 0.0
    if costs.ndim != 2 or costs.shape[0] != costs.shape[1]:
        raise ValueError("Assignment cost matrix must be square.")
    rows, columns = linear_sum_assignment(costs)
    return float(costs[rows, columns].sum())


def match_observations(
    observations: list[SpotObservation],
    matcher: SpotMatcher | None = None,
) -> tuple[list[MatchedSpotObservation], list[SpotDefinition]]:
    return (matcher or ExactGenotypeSpotMatcher()).match(observations)


def extract_transitions(
    matched_observations: list[MatchedSpotObservation],
    transition_policy: TransitionPolicy | None = None,
) -> list[SpotTransition]:
    policy = transition_policy or ConsecutiveSpotTransitionPolicy()
    by_run: dict[str, list[MatchedSpotObservation]] = {}
    for item in matched_observations:
        by_run.setdefault(item.observation.run_dir, []).append(item)

    transitions: list[SpotTransition] = []
    for run_dir in sorted(by_run):
        transitions.extend(policy.extract(by_run[run_dir]))
    return transitions


GRAPH_METRIC_NAMES = [
    "n_nodes",
    "n_best",
    "n_sinks",
    "n_edges",
    "density",
    "avg_deg",
    "max_in_deg",
    "max_out_deg",
    "n_components",
    "prop_reach_best",
    "count_best",
    "avg_path_best",
    "avg_in_deg_best",
    "avg_fit_dev",
    "n_sources",
    "prop_improving",
    "prop_worsening",
    "prop_equal",
    "best_basin_weight",
    "avg_basin_weight",
]


def per_run_obn_graph_metrics(
    matched: list[MatchedSpotObservation],
    spots: list[SpotDefinition],
    transitions: list[SpotTransition],
    *,
    objective_count: int,
    objectives_minimize: list[bool],
) -> list[JsonDict]:
    matched_by_run: dict[str, list[MatchedSpotObservation]] = {}
    for item in matched:
        matched_by_run.setdefault(item.observation.run_dir, []).append(item)

    transitions_by_run: dict[str, list[SpotTransition]] = {}
    for transition in transitions:
        transitions_by_run.setdefault(transition.run_dir, []).append(transition)

    spot_lookup = {spot.spot_id: spot for spot in spots}
    rows = []
    for run_dir in sorted(matched_by_run):
        run_matched = sorted(
            matched_by_run[run_dir],
            key=lambda item: (
                item.observation.sequence_index,
                item.observation.iteration,
                item.observation.observation_id,
            ),
        )
        run_transitions = transitions_by_run.get(run_dir, [])
        end_result = run_end_result(
            run_matched,
            objective_count=objective_count,
            objectives_minimize=objectives_minimize,
        )
        metrics = compute_ppsn_metrics_for_run(
            run_matched,
            run_transitions,
            spot_lookup,
            objective_count=objective_count,
            objectives_minimize=objectives_minimize,
        )
        rows.append(
            {
                "run_dir": run_dir,
                "run_id": run_matched[-1].observation.run_id if run_matched else None,
                "run_index": run_matched[-1].observation.run_index
                if run_matched
                else None,
                "end_result": end_result,
                "metrics": metrics,
            }
        )
    return rows


def run_end_result(
    matched: list[MatchedSpotObservation],
    *,
    objective_count: int,
    objectives_minimize: list[bool],
) -> float | None:
    values = [
        float(item.observation.objective_value)
        for item in matched
        if item.observation.objective_value is not None
    ]
    if not values:
        return None
    if objective_count > 1:
        return max(values)
    return min(values) if all(objectives_minimize) else max(values)


def compute_ppsn_metrics_for_run(
    matched: list[MatchedSpotObservation],
    transitions: list[SpotTransition],
    spot_lookup: dict[str, SpotDefinition],
    *,
    objective_count: int,
    objectives_minimize: list[bool],
) -> JsonDict:
    node_ids = sorted({item.spot_id for item in matched})
    node_index = {node_id: index for index, node_id in enumerate(node_ids)}
    nnodes = len(node_ids)

    edge_counts: dict[tuple[str, str], int] = {}
    for transition in transitions:
        if transition.source == transition.target:
            continue
        edge = (transition.source, transition.target)
        edge_counts[edge] = edge_counts.get(edge, 0) + 1
        if transition.source not in node_index:
            node_index[transition.source] = len(node_ids)
            node_ids.append(transition.source)
        if transition.target not in node_index:
            node_index[transition.target] = len(node_ids)
            node_ids.append(transition.target)
    nnodes = len(node_ids)
    nedges = len(edge_counts)

    observations_by_spot: dict[str, list[SpotObservation]] = {
        node_id: [] for node_id in node_ids
    }
    for item in matched:
        observations_by_spot.setdefault(item.spot_id, []).append(item.observation)

    fitness = {
        node_id: spot_metric_fitness(
            observations_by_spot.get(node_id, []),
            spot_lookup.get(node_id),
            objective_count=objective_count,
            objectives_minimize=objectives_minimize,
        )
        for node_id in node_ids
    }
    finite_fitness = [value for value in fitness.values() if math.isfinite(value)]
    best_fitness = min(finite_fitness) if finite_fitness else float("nan")
    best_ids = [
        node_id
        for node_id, value in fitness.items()
        if math.isfinite(value) and value <= best_fitness
    ]

    in_degrees = {node_id: 0 for node_id in node_ids}
    out_degrees = {node_id: 0 for node_id in node_ids}
    edge_types = []
    for source, target in sorted(edge_counts):
        out_degrees[source] = out_degrees.get(source, 0) + 1
        in_degrees[target] = in_degrees.get(target, 0) + 1
        source_fitness = fitness[source]
        target_fitness = fitness[target]
        if target_fitness < source_fitness:
            edge_types.append("Improving")
        elif target_fitness > source_fitness:
            edge_types.append("Worsening")
        else:
            edge_types.append("Equal")

    source_ids = [node_id for node_id in node_ids if in_degrees.get(node_id, 0) == 0]
    sink_ids = [node_id for node_id in node_ids if out_degrees.get(node_id, 0) == 0]
    basin_weights = run_basin_weights(matched, node_ids)
    total_basin_weight = sum(basin_weights.values())
    best_basin_weight = (
        sum(basin_weights.get(node_id, 0) for node_id in best_ids) / total_basin_weight
        if total_basin_weight > 0
        else 0.0
    )
    node_counts = {
        node_id: len(observations_by_spot.get(node_id, [])) for node_id in node_ids
    }
    total_count = sum(node_counts.values())
    count_best = (
        sum(node_counts.get(node_id, 0) for node_id in best_ids) / total_count
        if total_count > 0
        else 0.0
    )
    prop_reach_best, avg_path_best = source_to_best_metrics(
        node_ids,
        sorted(edge_counts),
        best_ids,
        source_ids,
    )
    all_degrees = [
        in_degrees.get(node_id, 0) + out_degrees.get(node_id, 0)
        for node_id in node_ids
    ]

    return {
        "n_nodes": nnodes,
        "n_best": len(best_ids),
        "n_sinks": len(sink_ids),
        "n_edges": nedges,
        "density": (nedges / (nnodes * (nnodes - 1))) if nnodes > 1 else 0.0,
        "avg_deg": float(np.mean(all_degrees)) if all_degrees else float("nan"),
        "max_in_deg": max(in_degrees.values()) if in_degrees else 0,
        "max_out_deg": max(out_degrees.values()) if out_degrees else 0,
        "n_components": weak_component_count(node_ids, sorted(edge_counts)),
        "prop_reach_best": prop_reach_best,
        "count_best": count_best,
        "avg_path_best": avg_path_best,
        "avg_in_deg_best": mean_or_nan([in_degrees[node_id] for node_id in best_ids]),
        "avg_fit_dev": mean_or_nan(
            [abs(best_fitness - value) for value in finite_fitness]
        ),
        "n_sources": len(source_ids),
        "prop_improving": edge_types.count("Improving") / nedges if nedges else 0.0,
        "prop_worsening": edge_types.count("Worsening") / nedges if nedges else 0.0,
        "prop_equal": edge_types.count("Equal") / nedges if nedges else 0.0,
        "best_basin_weight": best_basin_weight,
        "avg_basin_weight": mean_or_nan(list(basin_weights.values())),
    }


def spot_metric_fitness(
    observations: list[SpotObservation],
    spot: SpotDefinition | None,
    *,
    objective_count: int,
    objectives_minimize: list[bool],
) -> float:
    values = [
        float(observation.objective_value)
        for observation in observations
        if observation.objective_value is not None
    ]
    if not values and spot is not None:
        values = [float(value) for value in spot.objective_values]
    if not values:
        return float("nan")
    mean_value = float(np.mean(values))
    if objective_count > 1:
        return -mean_value
    if all(objectives_minimize):
        return mean_value
    return -mean_value


def run_basin_weights(
    matched: list[MatchedSpotObservation],
    node_ids: list[str],
) -> dict[str, int]:
    weights = {node_id: 0 for node_id in node_ids}
    ordered = sorted(
        matched,
        key=lambda item: (
            item.observation.sequence_index,
            item.observation.iteration,
            item.observation.observation_id,
        ),
    )
    for first, second in zip(ordered, ordered[1:]):
        if first.spot_id == second.spot_id:
            weights[first.spot_id] = weights.get(first.spot_id, 0) + 1
    return weights


def source_to_best_metrics(
    node_ids: list[str],
    edges: list[tuple[str, str]],
    best_ids: list[str],
    source_ids: list[str],
) -> tuple[float, float]:
    if not edges or not best_ids or len(node_ids) <= 1:
        return 1.0, 0.0
    starts = (
        source_ids
        if source_ids
        else [node_id for node_id in node_ids if node_id not in best_ids]
    )
    if not starts:
        return 1.0, 0.0

    adjacency: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    for source, target in edges:
        adjacency.setdefault(source, []).append(target)
    best_set = set(best_ids)
    distances = []
    reached = 0
    for start in starts:
        node_distances = shortest_distances_from(start, adjacency)
        best_distances = [
            node_distances[best_id]
            for best_id in best_set
            if best_id in node_distances
        ]
        if best_distances:
            reached += 1
            distances.extend(best_distances)
    prop_reach_best = reached / len(starts)
    avg_path_best = float(np.mean(distances)) if distances else float("nan")
    return prop_reach_best, avg_path_best


def shortest_distances_from(
    start: str,
    adjacency: dict[str, list[str]],
) -> dict[str, int]:
    queue = [(start, 0)]
    distances = {start: 0}
    while queue:
        node_id, distance = queue.pop(0)
        for neighbor in adjacency.get(node_id, []):
            if neighbor in distances:
                continue
            distances[neighbor] = distance + 1
            queue.append((neighbor, distance + 1))
    return distances


def weak_component_count(
    node_ids: list[str],
    edges: list[tuple[str, str]],
) -> int:
    if not node_ids:
        return 0
    adjacency: dict[str, set[str]] = {node_id: set() for node_id in node_ids}
    for source, target in edges:
        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set()).add(source)
    seen: set[str] = set()
    components = 0
    for node_id in node_ids:
        if node_id in seen:
            continue
        components += 1
        stack = [node_id]
        seen.add(node_id)
        while stack:
            current = stack.pop()
            for neighbor in adjacency.get(current, set()):
                if neighbor in seen:
                    continue
                seen.add(neighbor)
                stack.append(neighbor)
    return components


def summarize_metric_rows(per_run: list[JsonDict]) -> list[JsonDict]:
    rows = []
    end_results = [item.get("end_result") for item in per_run]
    for metric_name in GRAPH_METRIC_NAMES:
        values = [item["metrics"].get(metric_name) for item in per_run]
        finite_values = finite_float_values(values)
        rows.append(
            {
                "metric": metric_name,
                "average": float(np.mean(finite_values)) if finite_values else None,
                "median": float(np.median(finite_values)) if finite_values else None,
                "correlation_with_end_result": pearson_correlation(
                    values,
                    end_results,
                ),
            }
        )
    return rows


def graph_metrics_from_network(network: JsonDict, *, minimize: bool) -> JsonDict:
    """Compute PPSN-style metrics for one complete aggregate graph."""
    nodes = list(network.get("nodes", []))
    node_ids = [str(node["id"]) for node in nodes]
    node_by_id = {str(node["id"]): node for node in nodes}
    edges = sorted(
        {
            (str(edge["source"]), str(edge["target"]))
            for edge in network.get("edges", [])
            if str(edge["source"]) != str(edge["target"])
        }
    )
    in_degrees = {node_id: 0 for node_id in node_ids}
    out_degrees = {node_id: 0 for node_id in node_ids}
    for source, target in edges:
        in_degrees[target] = in_degrees.get(target, 0) + 1
        out_degrees[source] = out_degrees.get(source, 0) + 1

    values = {
        node_id: _network_node_value(node_by_id[node_id]) for node_id in node_ids
    }
    finite_values = [value for value in values.values() if math.isfinite(value)]
    best_value = (
        (min(finite_values) if minimize else max(finite_values))
        if finite_values
        else float("nan")
    )
    best_ids = [
        node_id
        for node_id, value in values.items()
        if math.isfinite(value) and value == best_value
    ]
    source_ids = [node_id for node_id in node_ids if in_degrees.get(node_id, 0) == 0]
    sink_ids = [node_id for node_id in node_ids if out_degrees.get(node_id, 0) == 0]
    prop_reach_best, avg_path_best = source_to_best_metrics(
        node_ids, edges, best_ids, source_ids
    )
    edge_types = []
    for source, target in edges:
        source_value, target_value = values[source], values[target]
        if not math.isfinite(source_value) or not math.isfinite(target_value):
            edge_types.append("Equal")
        elif (target_value < source_value) if minimize else (target_value > source_value):
            edge_types.append("Improving")
        elif target_value == source_value:
            edge_types.append("Equal")
        else:
            edge_types.append("Worsening")

    observation_counts = {
        node_id: int(node_by_id[node_id].get("observation_count", 0))
        for node_id in node_ids
    }
    basin_weights = {
        node_id: int(node_by_id[node_id].get("w_merged", 0))
        for node_id in node_ids
    }
    total_observations = sum(observation_counts.values())
    total_basin_weight = sum(basin_weights.values())
    all_degrees = [
        in_degrees.get(node_id, 0) + out_degrees.get(node_id, 0)
        for node_id in node_ids
    ]
    nedges, nnodes = len(edges), len(node_ids)
    return {
        "n_nodes": nnodes,
        "n_best": len(best_ids),
        "n_sinks": len(sink_ids),
        "n_edges": nedges,
        "density": nedges / (nnodes * (nnodes - 1)) if nnodes > 1 else 0.0,
        "avg_deg": mean_or_nan(all_degrees),
        "max_in_deg": max(in_degrees.values()) if in_degrees else 0,
        "max_out_deg": max(out_degrees.values()) if out_degrees else 0,
        "n_components": weak_component_count(node_ids, edges),
        "prop_reach_best": prop_reach_best,
        "count_best": (
            sum(observation_counts.get(node_id, 0) for node_id in best_ids)
            / total_observations
            if total_observations else 0.0
        ),
        "avg_path_best": avg_path_best,
        "avg_in_deg_best": mean_or_nan(
            [in_degrees.get(node_id, 0) for node_id in best_ids]
        ),
        "avg_fit_dev": mean_or_nan(
            [abs(best_value - value) for value in finite_values]
        ),
        "n_sources": len(source_ids),
        "prop_improving": edge_types.count("Improving") / nedges if nedges else 0.0,
        "prop_worsening": edge_types.count("Worsening") / nedges if nedges else 0.0,
        "prop_equal": edge_types.count("Equal") / nedges if nedges else 0.0,
        "best_basin_weight": (
            sum(basin_weights.get(node_id, 0) for node_id in best_ids)
            / total_basin_weight
            if total_basin_weight else 0.0
        ),
        "avg_basin_weight": mean_or_nan(list(basin_weights.values())),
    }


def _network_node_value(node: JsonDict) -> float:
    value = node.get("objective", {}).get("mean")
    if value is None:
        return float("nan")
    return float(value)


def pearson_correlation(
    first: list[Any],
    second: list[Any],
) -> float | None:
    pairs = [
        (float(left), float(right))
        for left, right in zip(first, second)
        if left is not None
        and right is not None
        and math.isfinite(float(left))
        and math.isfinite(float(right))
    ]
    if len(pairs) < 2:
        return None
    left_values = np.array([left for left, _ in pairs], dtype=float)
    right_values = np.array([right for _, right in pairs], dtype=float)
    left_centered = left_values - np.mean(left_values)
    right_centered = right_values - np.mean(right_values)
    denominator = float(
        np.sqrt(np.sum(left_centered * left_centered))
        * np.sqrt(np.sum(right_centered * right_centered))
    )
    if denominator == 0.0:
        return None
    return float(np.sum(left_centered * right_centered) / denominator)


def finite_float_values(values: list[Any]) -> list[float]:
    finite = []
    for value in values:
        if value is None:
            continue
        candidate = float(value)
        if math.isfinite(candidate):
            finite.append(candidate)
    return finite


def mean_or_nan(values: list[Any]) -> float:
    finite = finite_float_values(values)
    return float(np.mean(finite)) if finite else float("nan")


def none_for_nan(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: none_for_nan(item) for key, item in value.items()}
    if isinstance(value, list):
        return [none_for_nan(item) for item in value]
    return value


def write_obn_graph_metrics_html(
    path: Path,
    payloads: JsonDict | list[JsonDict],
    *,
    description: dict[str, str] | None = None,
) -> None:
    path.write_text(obn_graph_metrics_html(payloads, description=description), encoding="utf-8")


def obn_graph_metrics_html(
    payloads: JsonDict | list[JsonDict],
    *,
    description: dict[str, str] | None = None,
) -> str:
    available = payloads if isinstance(payloads, list) else [payloads]
    if not available:
        raise ValueError("At least one OBN graph-metrics payload is required.")
    payload = next(
        (item for item in available if item.get("artifact_id") == "earth_mover"),
        available[0],
    )
    rows = graph_metrics_table_rows(payload)
    embedded_payloads = json.dumps(available, separators=(",", ":")).replace(
        "</", "<\\/"
    )
    problem_note = ""
    problem_dialog = ""
    if description is not None:
        problem_note = (
            '<button type="button" class="problem-note" id="problem-description-button">'
            f'{escape(description["short"])}</button>'
        )
        problem_dialog = (
            '<dialog id="problem-description-dialog" class="problem-dialog">'
            '<div class="dialog-head"><h2>Problem and decision domain</h2>'
            '<button type="button" id="close-problem-description">Close</button></div>'
            f'<div class="problem-description">{markdown_to_html(description["markdown"])}</div>'
            f'<p><a href="problem_descriptions/{escape(description["artifact"])}" '
            'target="_blank">Open the Markdown artifact</a></p></dialog>'
        )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(str(payload["experiment"]))}: OBN graph metrics</title>
<style>
:root {{ --ink:#172033; --muted:#667085; --line:#d9e1ec; --page:#f5f7fb; --panel:#fff; --accent:#0f766e; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--page); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }}
main {{ max-width:1120px; margin:0 auto; padding:28px 18px 44px; }}
h1 {{ margin:0 0 8px; font-size:24px; }}
p {{ color:var(--muted); line-height:1.45; }}
.panel {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:16px; }}
.meta {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; margin:14px 0; }}
.metric {{ border:1px solid var(--line); border-radius:6px; padding:9px 10px; background:#fff; }}
.metric span {{ display:block; color:var(--muted); font-size:12px; }}
.metric strong {{ display:block; margin-top:3px; }}
.distance-control {{ display:flex; align-items:center; gap:10px; margin:14px 0; }}
.distance-control label {{ color:var(--muted); font-size:13px; font-weight:650; }}
.distance-control select {{ min-width:220px; border:1px solid var(--line); border-radius:6px; background:#fff; color:var(--ink); padding:7px 9px; font:inherit; }}
table {{ width:100%; border-collapse:collapse; margin-top:14px; background:#fff; }}
th,td {{ border-bottom:1px solid var(--line); padding:8px 10px; text-align:right; font-size:13px; }}
th:first-child,td:first-child {{ text-align:left; }}
th {{ color:#475467; background:#f8fafc; font-weight:650; }}
code {{ background:#eef2f7; padding:1px 4px; border-radius:4px; }}
.scroll-value {{ display:block; max-width:100%; overflow-x:auto; white-space:nowrap; }}
.toggle {{ display:flex; align-items:center; gap:8px; margin:10px 0; color:var(--muted); font-size:13px; }}
.toggle input {{ width:auto; min-height:auto; margin:0; }}
.correlation-colors .corr-pos-weak {{ background:#ecfdf5; }}
.correlation-colors .corr-pos-medium {{ background:#bbf7d0; }}
.correlation-colors .corr-pos-strong {{ background:#4ade80; color:#052e16; font-weight:650; }}
.correlation-colors .corr-neg-weak {{ background:#fff7ed; }}
.correlation-colors .corr-neg-medium {{ background:#fed7aa; }}
.correlation-colors .corr-neg-strong {{ background:#fb923c; color:#431407; font-weight:650; }}
.problem-note {{ display:block; max-width:780px; margin:0 0 12px; padding:0; border:0; background:none; color:#175cd3; font:inherit; line-height:1.45; text-align:left; text-decoration:underline; text-underline-offset:3px; cursor:pointer; }}
dialog {{ border:1px solid var(--line); border-radius:9px; box-shadow:0 20px 50px #1b2b4555; max-height:calc(100vh - 28px); padding:20px 22px; }} dialog::backdrop {{ background:#172a4599; }} .problem-dialog {{ width:min(900px,50vw); min-width:min(620px,calc(100vw - 28px)); }} .dialog-head {{ display:flex; justify-content:space-between; gap:24px; }} .problem-description p {{ color:var(--ink); }} .problem-description a {{ color:#175cd3; }}
</style>
</head>
<body>
<main>
<h1>{escape(str(payload["experiment"]))}: OBN Graph Metrics</h1>
<p>Metrics for each available OBN flavor and compatible set-distance graph at its suggested threshold.</p>
{problem_note}
<section class="panel">
<div class="distance-control">
  <label for="distance-select">OBN flavor and set distance</label>
  <select id="distance-select"></select>
</div>
<div class="meta">
  <div class="metric"><span>Runs</span><strong id="metric-runs">{payload["runs"]}</strong></div>
  <div class="metric"><span>Method</span><strong id="metric-method" class="scroll-value">{escape(str(payload["method"]))}</strong></div>
  <div class="metric"><span>Default threshold</span><strong id="metric-threshold">{format_metric_value(payload["threshold"])}</strong></div>
</div>
<p>Each value describes one complete aggregate graph; it is not an average or median over per-run graphs. Self-loop edges are excluded by the PPSN formulas.</p>
<table id="graph-metrics-table">
<thead><tr><th>Metric</th><th>Displayed graph</th><th>Default graph</th></tr></thead>
<tbody id="graph-metrics-body">
{rows}
</tbody>
</table>
</section>
</main>
{problem_dialog}
<script>
const PAYLOADS={embedded_payloads};
const select=document.getElementById("distance-select");
const body=document.getElementById("graph-metrics-body");
const format=value=>{{
  if (value===null || value===undefined || !Number.isFinite(Number(value))) return "n/a";
  const number=Number(value), absolute=Math.abs(number);
  return absolute>=1000 || (absolute>0 && absolute<.001)
    ? number.toExponential(4) : Number(number.toPrecision(6)).toString();
}};
function showPayload(index) {{
  const payload=PAYLOADS[index];
  document.getElementById("metric-runs").textContent=payload.runs;
  document.getElementById("metric-method").textContent=payload.method;
  document.getElementById("metric-threshold").textContent=format(payload.threshold);
  body.replaceChildren(...payload.rows.map(row=>{{
    const tr=document.createElement("tr");
    const name=document.createElement("td");
    const displayed=document.createElement("td");
    const canonical=document.createElement("td");
    name.textContent=row.metric;
    displayed.dataset.graphMetric=row.metric;
    displayed.textContent=format(row.displayed_graph);
    canonical.textContent=format(row.default_graph);
    tr.append(name,displayed,canonical);
    return tr;
  }}));
}}
PAYLOADS.forEach((payload,index)=>{{
  const option=document.createElement("option");
  option.value=String(index);
  option.textContent=payload.artifact_label||payload.artifact_id;
  option.selected=payload.artifact_id==={json.dumps(str(payload.get("artifact_id", "")))};
  select.append(option);
}});
select.addEventListener("change",()=>showPayload(Number(select.value)));
showPayload(Number(select.value||0));
const problemButton=document.getElementById("problem-description-button"),problemDialog=document.getElementById("problem-description-dialog");if(problemButton&&problemDialog){{problemButton.addEventListener("click",()=>problemDialog.showModal());document.getElementById("close-problem-description").addEventListener("click",()=>problemDialog.close());problemDialog.addEventListener("click",event=>{{if(event.target===problemDialog)problemDialog.close();}});}}
</script>
</body>
</html>
"""


def graph_metrics_table_rows(payload: JsonDict) -> str:
    return "\n".join(
        "<tr>"
        f"<td>{escape(str(row['metric']))}</td>"
        f"<td data-graph-metric=\"{escape(str(row['metric']), quote=True)}\">"
        f"{format_metric_value(row.get('displayed_graph'))}</td>"
        f"<td>{format_metric_value(row.get('default_graph'))}</td>"
        "</tr>"
        for row in payload.get("rows", [])
    )


def graph_metrics_table_fragment(payload: JsonDict) -> str:
    rows = graph_metrics_table_rows(payload)
    return (
        "<div class=\"obn-graph-metrics-summary\">"
        "<p>Metrics use the complete current graph (before the visual node limit) "
        "and the default population/genome Earth-Mover graph at suggested threshold "
        f"<strong>{format_metric_value(payload.get('threshold'))}</strong>. "
        "Values describe single aggregate graphs; self-loops are excluded.</p>"
        "<table class=\"graph-metrics-table\"><thead><tr><th>Metric</th>"
        "<th>Displayed graph</th><th>Default graph</th>"
        "</tr></thead><tbody>"
        f"{rows}</tbody></table></div>"
    )


def format_metric_value(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return escape(str(value))
    if not math.isfinite(number):
        return "n/a"
    if abs(number) >= 1000 or (0 < abs(number) < 0.001):
        return f"{number:.4e}"
    return f"{number:.6g}"


def correlation_css_class(value: Any) -> str:
    if value is None:
        return "corr-none"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "corr-none"
    if not math.isfinite(number) or number == 0.0:
        return "corr-none"
    direction = "pos" if number > 0.0 else "neg"
    magnitude = abs(number)
    if magnitude >= 0.7:
        strength = "strong"
    elif magnitude >= 0.4:
        strength = "medium"
    elif magnitude >= 0.2:
        strength = "weak"
    else:
        return "corr-none"
    return f"corr-{direction}-{strength}"


def inject_graph_metrics_button(
    html_path: Path,
    metrics_href: str,
    payload: JsonDict,
) -> None:
    if not html_path.exists():
        return
    html = html_path.read_text(encoding="utf-8")
    start = "<!-- OBN_GRAPH_METRICS_START -->"
    end = "<!-- OBN_GRAPH_METRICS_END -->"
    if start in html and end in html:
        before, rest = html.split(start, 1)
        _, after = rest.split(end, 1)
        html = before + after

    fragment = graph_metrics_modal_fragment(metrics_href, payload)
    html = html.replace("<h2>Artifacts</h2>", fragment + "\n  <h2>Artifacts</h2>", 1)
    html_path.write_text(html, encoding="utf-8")


def graph_metrics_modal_fragment(metrics_href: str, payload: JsonDict) -> str:
    table = graph_metrics_table_fragment(payload)
    href = escape(metrics_href, quote=True)
    return f"""<!-- OBN_GRAPH_METRICS_START -->
  <h2>Graph Metrics</h2>
  <button id="graph-metrics-button" type="button">Graph metrics</button>
  <div id="graph-metrics-modal" class="graph-metrics-modal" hidden>
    <div class="graph-metrics-dialog" role="dialog" aria-modal="true" aria-labelledby="graph-metrics-title">
      <div class="graph-metrics-head">
        <h2 id="graph-metrics-title">Graph Metrics</h2>
        <button id="graph-metrics-close" type="button">Close</button>
      </div>
      <p><a href="{href}">Open standalone metrics table</a></p>
      {table}
    </div>
  </div>
  <style>
  .graph-metrics-modal {{ position:fixed; inset:0; z-index:20; background:#0f172a99; padding:28px; overflow:auto; }}
  .graph-metrics-dialog {{ max-width:980px; margin:0 auto; background:#fff; border-radius:8px; padding:16px; box-shadow:0 18px 44px #0005; }}
  .graph-metrics-head {{ display:flex; align-items:center; justify-content:space-between; gap:12px; }}
  .graph-metrics-head h2 {{ margin:0; }}
  .graph-metrics-head button {{ width:auto; min-width:84px; }}
  .obn-graph-metrics-summary .toggle {{ display:flex; align-items:center; gap:8px; margin:10px 0; color:var(--muted); font-size:13px; }}
  .obn-graph-metrics-summary .toggle input {{ width:auto; min-height:auto; margin:0; }}
  .obn-graph-metrics-summary table {{ width:100%; border-collapse:collapse; margin-top:10px; }}
  .obn-graph-metrics-summary th,.obn-graph-metrics-summary td {{ border-bottom:1px solid var(--line); padding:7px 8px; text-align:right; font-size:12px; }}
  .obn-graph-metrics-summary th:first-child,.obn-graph-metrics-summary td:first-child {{ text-align:left; }}
  .obn-graph-metrics-summary th {{ background:#f8fafc; color:#475467; }}
  .obn-graph-metrics-summary .correlation-colors .corr-pos-weak {{ background:#ecfdf5; }}
  .obn-graph-metrics-summary .correlation-colors .corr-pos-medium {{ background:#bbf7d0; }}
  .obn-graph-metrics-summary .correlation-colors .corr-pos-strong {{ background:#4ade80; color:#052e16; font-weight:650; }}
  .obn-graph-metrics-summary .correlation-colors .corr-neg-weak {{ background:#fff7ed; }}
  .obn-graph-metrics-summary .correlation-colors .corr-neg-medium {{ background:#fed7aa; }}
  .obn-graph-metrics-summary .correlation-colors .corr-neg-strong {{ background:#fb923c; color:#431407; font-weight:650; }}
  </style>
  <script>
  (()=>{{
    const open=document.getElementById("graph-metrics-button");
    const modal=document.getElementById("graph-metrics-modal");
    const close=document.getElementById("graph-metrics-close");
    if (!open || !modal || !close) return;
    open.addEventListener("click",()=>{{ modal.hidden=false; }});
    close.addEventListener("click",()=>{{ modal.hidden=true; }});
    modal.addEventListener("click",event=>{{ if (event.target===modal) modal.hidden=true; }});
    document.addEventListener("keydown",event=>{{ if (event.key==="Escape") modal.hidden=true; }});
    const format=value=>{{
      if (value===null || value===undefined || !Number.isFinite(Number(value))) return "n/a";
      const number=Number(value), absolute=Math.abs(number);
      return absolute>=1000 || (absolute>0 && absolute<.001)
        ? number.toExponential(4) : Number(number.toPrecision(6)).toString();
    }};
    const metricsFor=network=>{{
      const nodes=network.nodes||[], ids=nodes.map(node=>String(node.id));
      const byId=new Map(nodes.map(node=>[String(node.id),node]));
      const edgeKeys=new Set((network.edges||[]).map(edge=>[String(edge.source),String(edge.target)]).filter(([source,target])=>source!==target).map(edge=>JSON.stringify(edge)));
      const edges=[...edgeKeys].map(key=>JSON.parse(key));
      const incoming=new Map(ids.map(id=>[id,0])), outgoing=new Map(ids.map(id=>[id,0]));
      edges.forEach(([source,target])=>{{outgoing.set(source,(outgoing.get(source)||0)+1);incoming.set(target,(incoming.get(target)||0)+1);}});
      const values=new Map(ids.map(id=>[id,Number(byId.get(id)?.objective?.mean)]));
      const finite=ids.filter(id=>Number.isFinite(values.get(id)));
      const minimize=DATA.settings.problem?.objective_count>1 ? false : !!DATA.settings.problem?.minimize;
      const bestValue=finite.length?(minimize?Math.min(...finite.map(id=>values.get(id))):Math.max(...finite.map(id=>values.get(id)))):NaN;
      const best=finite.filter(id=>values.get(id)===bestValue), bestSet=new Set(best);
      const sources=ids.filter(id=>(incoming.get(id)||0)===0), sinks=ids.filter(id=>(outgoing.get(id)||0)===0);
      const adjacency=new Map(ids.map(id=>[id,[]]));
      edges.forEach(([source,target])=>adjacency.get(source)?.push(target));
      const starts=sources.length?sources:ids.filter(id=>!bestSet.has(id));
      let reached=0, distances=[];
      starts.forEach(start=>{{
        const queue=[[start,0]], seen=new Set([start]), found=[];
        while(queue.length){{const [id,distance]=queue.shift();if(bestSet.has(id))found.push(distance);(adjacency.get(id)||[]).forEach(next=>{{if(!seen.has(next)){{seen.add(next);queue.push([next,distance+1]);}}}});}}
        if(found.length){{reached+=1;distances.push(...found);}}
      }});
      const undirected=new Map(ids.map(id=>[id,new Set()]));
      edges.forEach(([source,target])=>{{undirected.get(source)?.add(target);undirected.get(target)?.add(source);}});
      let components=0; const visited=new Set();
      ids.forEach(id=>{{if(visited.has(id))return;components+=1;const stack=[id];visited.add(id);while(stack.length){{(undirected.get(stack.pop())||[]).forEach(next=>{{if(!visited.has(next)){{visited.add(next);stack.push(next);}}}});}}}});
      const observationCount=id=>Number(byId.get(id)?.observation_count||0), basin=id=>Number(byId.get(id)?.w_merged||0);
      const totalObservations=ids.reduce((sum,id)=>sum+observationCount(id),0), totalBasin=ids.reduce((sum,id)=>sum+basin(id),0);
      const mean=values=>values.length?values.reduce((sum,value)=>sum+value,0)/values.length:null;
      let improving=0,worsening=0,equal=0;
      edges.forEach(([source,target])=>{{const left=values.get(source),right=values.get(target);if(!Number.isFinite(left)||!Number.isFinite(right)||left===right)equal+=1;else if(minimize?right<left:right>left)improving+=1;else worsening+=1;}});
      const degrees=ids.map(id=>(incoming.get(id)||0)+(outgoing.get(id)||0));
      return {{n_nodes:ids.length,n_best:best.length,n_sinks:sinks.length,n_edges:edges.length,density:ids.length>1?edges.length/(ids.length*(ids.length-1)):0,avg_deg:mean(degrees),max_in_deg:ids.length?Math.max(...ids.map(id=>incoming.get(id)||0)):0,max_out_deg:ids.length?Math.max(...ids.map(id=>outgoing.get(id)||0)):0,n_components:components,prop_reach_best:starts.length?reached/starts.length:1,count_best:totalObservations?best.reduce((sum,id)=>sum+observationCount(id),0)/totalObservations:0,avg_path_best:distances.length?mean(distances):(edges.length&&best.length&&ids.length>1?null:0),avg_in_deg_best:mean(best.map(id=>incoming.get(id)||0)),avg_fit_dev:mean(finite.map(id=>Math.abs(bestValue-values.get(id)))),n_sources:sources.length,prop_improving:edges.length?improving/edges.length:0,prop_worsening:edges.length?worsening/edges.length:0,prop_equal:edges.length?equal/edges.length:0,best_basin_weight:totalBasin?best.reduce((sum,id)=>sum+basin(id),0)/totalBasin:0,avg_basin_weight:mean(ids.map(basin))}};
    }};
    const refresh=()=>{{const metrics=metricsFor(currentNetwork);modal.querySelectorAll("[data-graph-metric]").forEach(cell=>{{cell.textContent=format(metrics[cell.dataset.graphMetric]);}});}};
    document.addEventListener("obn-network-changed",refresh);
  }})();
  </script>
<!-- OBN_GRAPH_METRICS_END -->"""


def aggregate_spot_network(
    spots: list[SpotDefinition],
    matched_observations: list[MatchedSpotObservation],
    transitions: list[SpotTransition],
) -> JsonDict:
    observations_by_spot: dict[str, list[MatchedSpotObservation]] = {
        spot.spot_id: [] for spot in spots
    }
    for item in matched_observations:
        observations_by_spot.setdefault(item.spot_id, []).append(item)

    matched_by_run: dict[str, list[MatchedSpotObservation]] = {}
    for item in matched_observations:
        matched_by_run.setdefault(item.observation.run_dir, []).append(item)

    terminal_spots: dict[str, str] = {}
    discovered_by_run: dict[str, set[str]] = {}
    for run_dir, run_items in matched_by_run.items():
        ordered = sorted(
            run_items,
            key=lambda item: (
                item.observation.sequence_index,
                item.observation.iteration,
                item.observation.observation_id,
            ),
        )
        terminal_spots[run_dir] = ordered[-1].spot_id
        discovered_by_run[run_dir] = {item.spot_id for item in ordered}

    leaving_spots_by_run: dict[str, set[str]] = {}
    merged_transition_counts = {spot.spot_id: 0 for spot in spots}
    edge_event_counts: dict[tuple[str, str], int] = {}
    edge_run_sets: dict[tuple[str, str], set[str]] = {}
    for transition in transitions:
        edge = (transition.source, transition.target)
        edge_event_counts[edge] = edge_event_counts.get(edge, 0) + 1
        edge_run_sets.setdefault(edge, set()).add(transition.run_dir)
        if transition.source != transition.target:
            leaving_spots_by_run.setdefault(transition.run_dir, set()).add(transition.source)

    stop_counts = {spot.spot_id: 0 for spot in spots}
    leave_counts = {spot.spot_id: 0 for spot in spots}
    run_discovery_counts = {spot.spot_id: 0 for spot in spots}
    for run_dir, spot_id in terminal_spots.items():
        stop_counts[spot_id] = stop_counts.get(spot_id, 0) + 1
        for discovered in discovered_by_run.get(run_dir, set()):
            run_discovery_counts[discovered] = run_discovery_counts.get(discovered, 0) + 1
        for leaving in leaving_spots_by_run.get(run_dir, set()):
            leave_counts[leaving] = leave_counts.get(leaving, 0) + 1
    for run_items in matched_by_run.values():
        ordered = sorted(
            run_items,
            key=lambda item: (
                item.observation.sequence_index,
                item.observation.iteration,
                item.observation.observation_id,
            ),
        )
        for first, second in zip(ordered, ordered[1:]):
            if first.spot_id == second.spot_id:
                merged_transition_counts[first.spot_id] = (
                    merged_transition_counts.get(first.spot_id, 0) + 1
                )

    nodes = []
    for spot in sorted(spots, key=lambda item: item.spot_id):
        observations = observations_by_spot.get(spot.spot_id, [])
        objective_values = spot.objective_values
        nodes.append(
            {
                "id": spot.spot_id,
                "representative_state": to_jsonable(spot.representative_state),
                "observation_count": len(observations),
                "first_iteration": min(
                    (item.observation.iteration for item in observations),
                    default=None,
                ),
                "run_discovery_count": int(run_discovery_counts.get(spot.spot_id, 0)),
                "w_stop": int(stop_counts.get(spot.spot_id, 0)),
                "w_leave": int(leave_counts.get(spot.spot_id, 0)),
                "w_merged": int(merged_transition_counts.get(spot.spot_id, 0)),
                "objective": summarize_values(objective_values),
            }
        )

    edges = [
        {
            "source": source,
            "target": target,
            "event_count": int(edge_event_counts[(source, target)]),
            "run_count": len(edge_run_sets[(source, target)]),
        }
        for source, target in sorted(edge_event_counts)
    ]
    return {
        "nodes": nodes,
        "edges": edges,
        "statistics": {
            "runs": len(discovered_by_run),
            "matched_observations": len(matched_observations),
            "transition_events": len(transitions),
            "spots": len(nodes),
            "edges": len(edges),
        },
        "semantics": {
            "w_stop": "Number of runs whose final matched observation is this spot.",
            "w_leave": (
                "Number of runs with at least one extracted non-self transition "
                "leaving this spot."
            ),
            "w_merged": (
                "Number of adjacent within-run observations that remained in "
                "this same matched spot after merging."
            ),
            "edge_event_count": "Number of extracted transition events.",
            "edge_run_count": "Number of runs containing at least one such transition.",
        },
    }


def canonical_state_key(state: Any) -> str:
    return json.dumps(to_jsonable(state), sort_keys=True, separators=(",", ":"))


def summarize_values(values: list[float]) -> JsonDict:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {"count": 0}
    return {
        "count": len(finite),
        "min": min(finite),
        "max": max(finite),
        "mean": float(np.mean(finite)),
    }


def evaluate_objective_matrix(
    solutions: list[Any],
    problem: Any,
    objective_count: int,
) -> np.ndarray:
    rows = []
    for solution in solutions:
        try:
            objectives = np.asarray(problem.evaluate(solution), dtype=float).reshape(-1)
        except (TypeError, ValueError):
            continue
        if objectives.size == objective_count and np.all(np.isfinite(objectives)):
            rows.append(objectives)
    if not rows:
        return np.empty((0, objective_count), dtype=float)
    return np.vstack(rows)


def sorted_numeric_rows(rows: list[Any]) -> list[list[float]]:
    normalized = [np.asarray(row, dtype=float).reshape(-1).tolist() for row in rows]
    return sorted(normalized, key=lambda row: tuple(row))


def update_unbounded_observed_archive(
    archive_solutions: list[list[float]],
    archive_objectives: np.ndarray,
    population: list[list[float]],
    objectives: np.ndarray,
    objectives_minimize: list[bool],
) -> tuple[list[list[float]], np.ndarray]:
    """Return the nondominated union without a cardinality cap."""
    combined_solutions = [*archive_solutions, *population]
    combined_objectives = (
        np.vstack([archive_objectives, objectives])
        if archive_objectives.size else objectives.copy()
    )
    unique: dict[str, tuple[list[float], np.ndarray]] = {}
    for solution, values in zip(combined_solutions, combined_objectives):
        key = canonical_state_key(solution)
        unique.setdefault(key, (list(solution), np.asarray(values, dtype=float)))
    ordered = sorted(unique.values(), key=lambda item: tuple(item[0]))
    matrix = np.vstack([item[1] for item in ordered])
    mask = pareto_front_mask(matrix, objectives_minimize)
    kept_solutions = [item[0] for item, keep in zip(ordered, mask) if keep]
    kept_objectives = matrix[mask]
    order = sorted(range(len(kept_solutions)), key=lambda index: tuple(kept_solutions[index]))
    return [kept_solutions[index] for index in order], kept_objectives[order]


def fixed_objective_bounds(problem: Any, objective_count: int) -> tuple[np.ndarray, np.ndarray] | None:
    metadata = getattr(problem, "metadata", {}) or {}
    lower = np.asarray(metadata.get("objective_lower_bounds", []), dtype=float)
    upper = np.asarray(metadata.get("objective_upper_bounds", []), dtype=float)
    if (
        lower.shape != (objective_count,)
        or upper.shape != (objective_count,)
        or not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
        or np.any(upper <= lower)
    ):
        return None
    return lower, upper


def objective_set_quality(
    objectives: np.ndarray,
    objectives_minimize: list[bool],
    problem: Any,
    objective_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    if objectives.size == 0:
        return float("nan")
    comparable = comparable_objective_values(objectives, objectives_minimize)
    comparable = comparable[pareto_front_mask(comparable, [True] * comparable.shape[1])]
    bounds = objective_bounds or fixed_objective_bounds(problem, objectives.shape[1])
    if bounds is not None:
        lower, upper = bounds
        reference_original = np.asarray([
            upper[index] if minimize else lower[index]
            for index, minimize in enumerate(objectives_minimize)
        ])
        reference = comparable_objective_values(
            reference_original.reshape(1, -1), objectives_minimize
        )[0]
        from pymoo.indicators.hv import HV

        return float(HV(ref_point=reference)(comparable))
    # Always larger-is-better for graph summaries when no fixed HV box exists.
    return -float(np.mean(np.sum(comparable, axis=1)))


def summarize_objective_matrix(matrix: np.ndarray) -> JsonDict:
    if matrix.size == 0:
        return {"count": 0}
    return {
        "count": int(matrix.shape[0]),
        "objectives": [
            {
                "index": int(index),
                "min": float(np.min(matrix[:, index])),
                "max": float(np.max(matrix[:, index])),
                "mean": float(np.mean(matrix[:, index])),
            }
            for index in range(matrix.shape[1])
        ],
    }


def pareto_front_mask(
    values: np.ndarray,
    objectives_minimize: list[bool],
) -> np.ndarray:
    comparable = comparable_objective_values(values, objectives_minimize)
    mask = np.ones(len(comparable), dtype=bool)
    for index, row in enumerate(comparable):
        if not mask[index]:
            continue
        dominated_by_other = np.all(comparable <= row, axis=1) & np.any(
            comparable < row,
            axis=1,
        )
        dominated_by_other[index] = False
        if np.any(dominated_by_other):
            mask[index] = False
    return mask


def comparable_objective_values(
    values: np.ndarray,
    objectives_minimize: list[bool],
) -> np.ndarray:
    signs = np.array([1.0 if minimize else -1.0 for minimize in objectives_minimize])
    return values * signs


def objective_preference_key(
    values: np.ndarray,
    objectives_minimize: list[bool],
) -> tuple[float, ...]:
    comparable = comparable_objective_values(values.reshape(1, -1), objectives_minimize)[0]
    return tuple(float(-value) for value in comparable)


def reference_point_for_objectives(
    objective_matrix: np.ndarray,
    objectives_minimize: list[bool],
) -> np.ndarray:
    comparable = comparable_objective_values(objective_matrix, objectives_minimize)
    span = np.ptp(comparable, axis=0)
    padding = np.where(span > 0.0, span * 0.1, 1.0)
    return np.max(comparable, axis=0) + padding


def exclusive_hypervolume_contributions_2d(
    objective_matrix: np.ndarray,
    objectives_minimize: list[bool],
    reference: np.ndarray | None = None,
) -> np.ndarray:
    contributions = np.zeros(objective_matrix.shape[0], dtype=float)
    if objective_matrix.size == 0:
        return contributions
    front_mask = pareto_front_mask(objective_matrix, objectives_minimize)
    front_indices = np.flatnonzero(front_mask)
    if front_indices.size == 0:
        return contributions
    comparable_front = comparable_objective_values(
        objective_matrix[front_indices],
        objectives_minimize,
    )
    if reference is None:
        reference = reference_point_for_objectives(objective_matrix, objectives_minimize)
    total = hypervolume_2d_minimization(comparable_front, reference)
    for output_index, original_index in enumerate(front_indices):
        reduced = np.delete(comparable_front, output_index, axis=0)
        contributions[original_index] = max(
            0.0,
            total - hypervolume_2d_minimization(reduced, reference),
        )
    return contributions


def hypervolume_reference_point(
    objective_matrix: np.ndarray,
    objectives_minimize: list[bool],
    problem: Any,
) -> np.ndarray:
    metadata = getattr(problem, "metadata", {})
    lower = metadata.get("objective_lower_bounds") if isinstance(metadata, dict) else None
    upper = metadata.get("objective_upper_bounds") if isinstance(metadata, dict) else None
    if lower is not None and upper is not None:
        lower_values = np.asarray(lower, dtype=float).reshape(-1)
        upper_values = np.asarray(upper, dtype=float).reshape(-1)
        if lower_values.size == len(objectives_minimize) and upper_values.size == len(
            objectives_minimize
        ):
            original_reference = np.array(
                [
                    upper_values[index] if minimize else lower_values[index]
                    for index, minimize in enumerate(objectives_minimize)
                ],
                dtype=float,
            )
            return comparable_objective_values(
                original_reference.reshape(1, -1),
                objectives_minimize,
            )[0]
    return reference_point_for_objectives(objective_matrix, objectives_minimize)


def hypervolume_2d_minimization(points: np.ndarray, reference: np.ndarray) -> float:
    if points.size == 0:
        return 0.0
    sorted_points = points[np.argsort(points[:, 0])]
    area = 0.0
    previous_y = float(reference[1])
    for x_value, y_value in sorted_points:
        width = max(0.0, float(reference[0] - x_value))
        height = max(0.0, previous_y - float(y_value))
        area += width * height
        previous_y = min(previous_y, float(y_value))
    return float(area)


def write_jsonl(path: Path, rows: list[JsonDict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(to_jsonable(row), sort_keys=True) + "\n")


def safe_filename_suffix(value: str) -> str:
    return "".join(
        character if character.isalnum() else "_" for character in value
    ).strip("_")


def save_obn_plot(
    network: JsonDict,
    output_path: Path,
    max_nodes: int,
    dpi: int,
) -> None:
    nodes = list(network.get("nodes", []))
    edges = list(network.get("edges", []))
    if not nodes:
        return

    ranked_nodes = sorted(
        nodes,
        key=lambda node: (
            int(node.get("w_stop", 0)) + int(node.get("w_leave", 0)),
            int(node.get("observation_count", 0)),
            str(node.get("id")),
        ),
        reverse=True,
    )
    visible_nodes = ranked_nodes[:max_nodes] if max_nodes > 0 else ranked_nodes
    visible = {node["id"] for node in visible_nodes}
    visible_edges = [
        edge
        for edge in edges
        if edge["source"] in visible and edge["target"] in visible
    ]

    angles = np.linspace(0.0, 2.0 * np.pi, len(visible_nodes), endpoint=False)
    positions = {
        node["id"]: np.array([np.cos(angle), np.sin(angle)])
        for node, angle in zip(visible_nodes, angles)
    }
    max_observations = max(int(node.get("observation_count", 1)) for node in visible_nodes)
    max_edge = max([int(edge.get("event_count", 1)) for edge in visible_edges] or [1])

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_title("Optimization behavior network")
    ax.axis("off")
    ax.set_aspect("equal")

    for edge in visible_edges:
        source = positions[edge["source"]]
        target = positions[edge["target"]]
        width = 0.7 + 2.8 * int(edge["event_count"]) / max_edge
        ax.annotate(
            "",
            xy=target,
            xytext=source,
            arrowprops={
                "arrowstyle": "->",
                "color": "0.35",
                "alpha": 0.35,
                "linewidth": width,
                "shrinkA": 12,
                "shrinkB": 12,
            },
        )

    for node in visible_nodes:
        spot_id = node["id"]
        x, y = positions[spot_id]
        size = 180.0 + 420.0 * math.sqrt(
            int(node.get("observation_count", 1)) / max_observations
        )
        color_value = int(node.get("w_stop", 0)) - int(node.get("w_leave", 0))
        color = "tab:green" if color_value > 0 else "tab:orange" if color_value < 0 else "tab:blue"
        ax.scatter([x], [y], s=size, color=color, edgecolor="black", linewidth=0.8, zorder=3)
        ax.text(x, y, spot_id.replace("spot-", ""), ha="center", va="center", fontsize=8, color="white")

    footer = (
        f"Showing {len(visible_nodes)} of {len(nodes)} spots. "
        "Green: more terminal than leaving runs; orange: more leaving than terminal runs."
    )
    ax.text(0.5, 0.02, footer, transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def write_obn_html(
    path: Path,
    experiment_name: str,
    experiment_settings: JsonDict,
    network: JsonDict,
    detector: SpotDetector,
    matcher: SpotMatcher,
    transition_policy: TransitionPolicy,
    outputs: JsonDict,
    max_visualized_nodes: int,
    methods: list[JsonDict] | None = None,
) -> None:
    if methods is None:
        methods = [
            {
                "name": method_name(
                    detector.metadata()["type"],
                    matcher.metadata()["type"],
                ),
                "network": network,
                "policies": {
                    "detector": detector.metadata(),
                    "matcher": matcher.metadata(),
                    "transitionPolicy": transition_policy.metadata(),
                },
                "policyExplanations": {
                    "detector": detector.limitation(),
                    "matcher": matcher.limitation(),
                    "transitionPolicy": transition_policy.limitation(),
                },
                "liveThreshold": False,
            }
        ]
    payload = {
        "experimentName": experiment_name,
        "network": network,
        "methods": methods,
        "settings": experiment_settings,
        "policies": {
            "detector": detector.metadata(),
            "matcher": matcher.metadata(),
            "transitionPolicy": transition_policy.metadata(),
        },
        "policyExplanations": {
            "detector": detector.limitation(),
            "matcher": matcher.limitation(),
            "transitionPolicy": transition_policy.limitation(),
        },
        "outputs": outputs,
        "maxVisualizedNodes": max_visualized_nodes,
        "fieldExplanations": {
            "w_stop": (
                "Run-incidence count: number of runs whose final matched "
                "observation is this spot. It is not a generation count."
            ),
            "w_leave": (
                "Run-incidence count: number of runs with at least one extracted "
                "non-self transition leaving this spot. Repeated departures in "
                "the same run are counted in edge event counts instead."
            ),
            "w_merged": (
                "Event count: number of adjacent observations within runs that "
                "were assigned to this same spot, i.e. generation-to-generation "
                "movement hidden by merging into one visual node."
            ),
            "event_count": "Extracted transition events for a directed edge.",
            "run_count": (
                "Run-incidence count: number of runs containing at least one "
                "occurrence of a directed edge."
            ),
            "observation_count": "Detected observations assigned to a spot.",
            "run_discovery_count": "Runs in which a spot was observed at least once.",
        },
    }
    data_json = json.dumps(to_jsonable(payload), separators=(",", ":")).replace("</", "<\\/")
    path.write_text(
        _OBN_HTML.replace("__OBN_DATA__", data_json).replace(
            "__TITLE__",
            escape(f"{experiment_name}: optimization behavior network"),
        ),
        encoding="utf-8",
    )


def html_method_payload(
    method: OBNAnalysisMethod,
    observations: list[SpotObservation],
    network: JsonDict,
) -> JsonDict:
    matcher_metadata = method.matcher.metadata()
    live_threshold = matcher_metadata.get("type") == "earth_mover_population"
    payload = {
        "name": method.name,
        "network": network,
        "policies": {
            "detector": method.detector.metadata(),
            "matcher": matcher_metadata,
            "transitionPolicy": method.transition_policy.metadata(),
        },
        "policyExplanations": {
            "detector": method.detector.limitation(),
            "matcher": method.matcher.limitation(),
            "transitionPolicy": method.transition_policy.limitation(),
        },
        "liveThreshold": live_threshold,
        "valueLabel": method_value_label(method),
        "colorExplanation": method_color_explanation(method),
    }
    if live_threshold:
        suggested_threshold = suggested_initial_population_threshold(
            observations,
            ground_distance=getattr(method.matcher, "ground_distance", "normalized_hamming"),
            coordinate_range=getattr(method.matcher, "coordinate_range", 1.0),
        )
        payload["threshold"] = (
            suggested_threshold
            if suggested_threshold is not None
            else matcher_metadata.get("threshold", 0.12)
        )
        payload["configuredThreshold"] = matcher_metadata.get("threshold", 0.12)
        payload["suggestedThreshold"] = suggested_threshold
        payload["thresholdAid"] = {
            "basis": (
                "Minimum pairwise earth mover distance among generation-0 "
                "whole-population observations, shifted to the nearest "
                "slider step below that distance."
            ),
            "reason": (
                "Randomly initialized populations are treated as unrelated "
                "baselines and should not merge into one visual node by default."
            ),
            "initial_population_observations": sum(
                1 for observation in observations if observation.iteration == 0
            ),
        }
        payload["observations"] = [
            {
                "observation_id": observation.observation_id,
                "run_dir": observation.run_dir,
                "run_id": observation.run_id,
                "run_index": observation.run_index,
                "sequence_index": observation.sequence_index,
                "iteration": observation.iteration,
                "evaluation_count": observation.evaluation_count,
                "state": observation.state,
                "objective_value": observation.objective_value,
                "population": observation.metadata.get("population", []),
            }
            for observation in observations
        ]
    return payload


def method_value_label(method: OBNAnalysisMethod) -> str:
    objective_value = method.detector.metadata().get("objective_value")
    if objective_value == "population_hypervolume":
        return "Population hypervolume"
    if objective_value == "exclusive_hypervolume_contribution":
        return "Exclusive HV contribution"
    return "Fitness"


def method_color_explanation(method: OBNAnalysisMethod) -> str:
    objective_value = method.detector.metadata().get("objective_value")
    if objective_value == "population_hypervolume":
        return (
            "Node color is based on a scalar multi-objective proxy: the mean "
            "two-objective dominated hypervolume of the whole-population "
            "observations assigned to the spot. Brighter nodes have larger "
            "population hypervolume under the fixed problem reference point."
        )
    if objective_value == "exclusive_hypervolume_contribution":
        return (
            "Node color is based on a scalar multi-objective proxy: the mean "
            "exclusive two-objective hypervolume contribution of the selected "
            "representative individual in observations assigned to the spot. "
            "Brighter nodes have larger unique Pareto-front contribution; this "
            "is a diversity contribution, not total population quality."
        )
    return (
        "Node color uses the mean scalar fitness/objective value of observations "
        "assigned to the spot. Brighter colors are better for this experiment's "
        "optimization direction."
    )


def suggested_initial_population_threshold(
    observations: list[SpotObservation],
    *,
    population_distance: str = "earth_mover",
    ground_distance: str = "normalized_hamming",
    coordinate_range: float = 1.0,
    sinkhorn_regularization: float = 0.05,
    sinkhorn_iterations: int = 200,
) -> float | None:
    initial = [
        observation
        for observation in observations
        if observation.iteration == 0 and observation.metadata.get("population")
    ]
    if len(initial) < 2:
        return None

    minimum_distance = float("inf")
    cache: dict[tuple[str, str], float] = {}
    for first_index, first in enumerate(initial):
        for second in initial[first_index + 1 :]:
            distance = population_distance_between_observations(
                first,
                second,
                cache,
                population_distance=population_distance,
                ground_distance=ground_distance,
                coordinate_range=coordinate_range,
                sinkhorn_regularization=sinkhorn_regularization,
                sinkhorn_iterations=sinkhorn_iterations,
            )
            if distance < minimum_distance:
                minimum_distance = distance
            if population_distance == "directed_hausdorff":
                reverse = population_distance_between_observations(
                    second, first, cache,
                    population_distance=population_distance,
                    ground_distance=ground_distance,
                    coordinate_range=coordinate_range,
                    sinkhorn_regularization=sinkhorn_regularization,
                    sinkhorn_iterations=sinkhorn_iterations,
                )
                minimum_distance = min(minimum_distance, reverse)
    if not math.isfinite(minimum_distance):
        return None
    if minimum_distance <= 0.0:
        return 0.0
    below_merge = float(np.nextafter(minimum_distance, 0.0))
    stepped = math.floor(below_merge / SUGGESTED_THRESHOLD_STEP) * SUGGESTED_THRESHOLD_STEP
    return max(0.0, float(stepped))


_OBN_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<script src="https://cdn.jsdelivr.net/npm/d3@7/dist/d3.min.js"></script>
<style>
:root { --ink:#172033; --muted:#667085; --line:#d9e1ec; --page:#f5f7fb; --panel:#fff; --accent:#0f766e; --leave:#d97706; --stop:#15803d; --blue:#2563eb; }
* { box-sizing:border-box; }
body { margin:0; background:var(--page); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
main { display:grid; grid-template-columns:minmax(0,1fr) 360px; min-height:100vh; }
#graph { width:100%; height:100vh; display:block; background:var(--panel); }
aside { border-left:1px solid var(--line); background:#fbfcfe; padding:16px; overflow:auto; }
h1 { margin:0 0 6px; font-size:18px; }
h2 { margin:18px 0 8px; font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:#475467; }
p { color:var(--muted); font-size:13px; line-height:1.42; margin:8px 0; }
button,input,select { width:100%; min-height:36px; border:1px solid #b8c2d6; border-radius:6px; background:#fff; color:var(--ink); font:inherit; padding:6px 8px; }
button { cursor:pointer; }
button:hover,input:hover,select:hover { border-color:var(--accent); }
label { display:grid; gap:6px; margin:12px 0; color:var(--muted); font-size:13px; }
label.toggle { display:flex; align-items:center; gap:8px; }
label.toggle input { width:auto; min-height:auto; margin:0; }
pre { margin:8px 0 0; padding:10px; max-height:260px; overflow:auto; border:1px solid var(--line); border-radius:6px; background:#fff; font-size:11px; line-height:1.35; }
.metric { display:flex; justify-content:space-between; gap:12px; margin:6px 0; font-size:13px; color:var(--muted); }
.metric strong { color:var(--ink); text-align:right; }
.row { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
.links a { display:block; color:var(--accent); text-decoration:none; font-size:13px; margin:5px 0; font-weight:600; }
.explain { padding:9px 10px; border-left:3px solid var(--accent); background:#eef7f5; color:#31544f; border-radius:4px; }
.notice { padding:9px 10px; background:#fff7ed; color:#9a3412; border-radius:6px; }
.node { cursor:grab; }
.node:active { cursor:grabbing; }
.node.dim { opacity:.18; }
.node-outer { stroke:#111827; stroke-width:.8px; fill-opacity:.22; }
.node-inner { stroke:#111827; stroke-width:.9px; fill-opacity:.92; }
.link { stroke:#667085; fill:none; }
.link.dim { opacity:.08; }
#tooltip { position:fixed; pointer-events:none; display:none; z-index:5; background:#111827; color:#fff; border-radius:5px; padding:8px 10px; font-size:12px; box-shadow:0 4px 14px #0003; max-width:320px; }
@media (max-width:900px) { main { grid-template-columns:1fr; } #graph { height:72vh; } aside { border-left:0; border-top:1px solid var(--line); } }
</style>
</head>
<body>
<main>
<svg id="graph" aria-label="Interactive optimization behavior network"></svg>
<aside>
  <h1 id="title"></h1>
  <p>Force-directed empirical spot network. Drag nodes, scroll to zoom, and hover for run counts and the method-specific scalar display value.</p>
  <label>Analysis method<select id="method-select"></select></label>
  <div id="threshold-controls" hidden>
    <label>Earth mover threshold<input id="threshold-slider" type="range" min="0" max="1" step="0.001"></label>
    <label>Threshold value<input id="threshold-input" type="number" min="0" max="1" step="0.001"></label>
    <div class="metric"><span>Suggested threshold</span><strong id="suggested-threshold">n/a</strong></div>
    <button id="use-suggested-threshold" type="button">Use suggested threshold</button>
    <p class="explain">Changing this threshold reclusters whole-population observations in the browser using the same online representative-assignment policy.</p>
  </div>
  <h2>Summary</h2>
  <div class="metric"><span>Runs</span><strong id="runs"></strong></div>
  <div class="metric"><span>Observations</span><strong id="observations"></strong></div>
  <div class="metric"><span>Spots</span><strong id="spots"></strong></div>
  <div class="metric"><span>Edges</span><strong id="edges"></strong></div>
  <div class="metric"><span>Transition events</span><strong id="transition-events"></strong></div>
  <label class="toggle"><input id="single-run-aggregated" type="checkbox" checked> Single run aggregated edges</label>
  <label>Node display limit<input id="node-limit" type="number" min="1" step="1"></label>
  <div class="row"><button id="apply-limit">Apply</button><button id="show-all">Show all</button></div>
  <button id="reset">Reset layout</button>
  <label>Highlight spot<select id="spot-filter"><option value="">None</option></select></label>
  <h2>Visual Encoding</h2>
  <p class="explain"><strong>Inner circle size:</strong> proportional to <code>w_stop</code>, the number of runs whose final matched observation is this spot.</p>
  <p class="explain"><strong>Outer circle size:</strong> proportional to <code>w_leave</code>, the number of runs with at least one non-self transition leaving this spot in the full extracted network.</p>
  <p class="explain"><strong>Node color:</strong> <span id="node-color-explain"></span></p>
  <p class="explain"><strong>Edges:</strong> <span id="edge-visual-explain"></span></p>
  <h2>Counts</h2>
  <p class="explain"><strong>w_stop:</strong> <span id="w-stop-explain"></span></p>
  <p class="explain"><strong>w_leave:</strong> <span id="w-leave-explain"></span></p>
  <p class="explain"><strong>w_merged:</strong> <span id="w-merged-explain"></span></p>
  <p class="explain"><strong>Edges:</strong> <span id="edge-explain"></span></p>
  <h2>Policies</h2>
  <div class="metric"><span>Detector</span><strong id="detector-type"></strong></div>
  <p id="detector-explain"></p>
  <div class="metric"><span>Matcher</span><strong id="matcher-type"></strong></div>
  <p id="matcher-explain"></p>
  <div class="metric"><span>Transitions</span><strong id="transition-type"></strong></div>
  <p id="transition-explain"></p>
  <h2>Experiment</h2>
  <div class="metric"><span>Problem</span><strong id="problem"></strong></div>
  <div class="metric"><span>Optimizer</span><strong id="optimizer"></strong></div>
  <div class="metric"><span>Target runs</span><strong id="target-runs"></strong></div>
  <div class="metric"><span>Base seed</span><strong id="base-seed"></strong></div>
  <div class="metric"><span>Iterations</span><strong id="iterations"></strong></div>
  <p class="explain">The full block below is the serialized experiment configuration used for this analysis: problem, optimizer, run budget, seeds, and analyzer policy settings.</p>
  <pre id="settings-json"></pre>
  <h2>Artifacts</h2>
  <div class="links" id="artifact-links"></div>
  <p class="notice">D3 is loaded from jsDelivr, so opening this interactive file requires internet access.</p>
</aside>
</main>
<div id="tooltip"></div>
<script>
const DATA=__OBN_DATA__;
const svg=d3.select("#graph"), tooltip=d3.select("#tooltip"), selector=d3.select("#spot-filter"), limitInput=d3.select("#node-limit"), methodSelect=d3.select("#method-select"), thresholdSlider=d3.select("#threshold-slider"), thresholdInput=d3.select("#threshold-input"), suggestedThresholdLabel=d3.select("#suggested-threshold"), singleRunAggregatedInput=d3.select("#single-run-aggregated");
let nodeLimit=DATA.maxVisualizedNodes, simulation, zoomBehavior, activeMethod=DATA.methods[0], currentNetwork=activeMethod.network, nodesAll=[], edgesAll=[];
document.getElementById("title").textContent=`${DATA.experimentName}: OBN`;
document.getElementById("w-stop-explain").textContent=DATA.fieldExplanations.w_stop;
document.getElementById("w-leave-explain").textContent=DATA.fieldExplanations.w_leave;
document.getElementById("w-merged-explain").textContent=DATA.fieldExplanations.w_merged;
document.getElementById("edge-explain").textContent=`${DATA.fieldExplanations.event_count} ${DATA.fieldExplanations.run_count}`;
document.getElementById("problem").textContent=DATA.settings.problem?.name || DATA.settings.problem?.class || "unknown";
document.getElementById("optimizer").textContent=DATA.settings.optimizer?.name || DATA.settings.optimizer?.class || "unknown";
document.getElementById("target-runs").textContent=DATA.settings.target_runs;
document.getElementById("base-seed").textContent=DATA.settings.base_seed;
document.getElementById("iterations").textContent=DATA.settings.max_iterations;
document.getElementById("settings-json").textContent=JSON.stringify(DATA.settings,null,2);
DATA.methods.forEach((method,index)=>methodSelect.append("option").attr("value",index).text(method.name));
for (const [label,filename] of Object.entries(DATA.outputs)) {
  d3.select("#artifact-links").append("a").attr("href",filename).text(`${label}: ${filename}`);
}
document.getElementById("apply-limit").addEventListener("click",()=>{nodeLimit=Math.max(1,Math.floor(+limitInput.property("value")||1));render();});
document.getElementById("show-all").addEventListener("click",()=>{nodeLimit=nodesAll.length;render();});
document.getElementById("reset").addEventListener("click",()=>render());
selector.on("change",()=>applyHighlight());
singleRunAggregatedInput.on("change",()=>{
  updateEdgeVisualExplanation();
  if (activeMethod.liveThreshold) rebuildThresholdNetwork();
  else render();
});
limitInput.on("keydown",event=>{if(event.key==="Enter"){nodeLimit=Math.max(1,Math.floor(+limitInput.property("value")||1));render();}});
methodSelect.on("change",()=>selectMethod(+methodSelect.property("value")));
thresholdSlider.on("input",()=>{thresholdInput.property("value",thresholdSlider.property("value"));rebuildThresholdNetwork();});
thresholdInput.on("change",()=>{thresholdSlider.property("value",thresholdInput.property("value"));rebuildThresholdNetwork();});
document.getElementById("use-suggested-threshold").addEventListener("click",()=>useSuggestedThreshold());
function selectMethod(index) {
  activeMethod=DATA.methods[index];
  if (activeMethod.liveThreshold) {
    document.getElementById("threshold-controls").hidden=false;
    const threshold=thresholdDefault(activeMethod);
    setThresholdControls(threshold);
    updateSuggestedThresholdLabel();
    currentNetwork=buildThresholdNetwork(activeMethod,threshold);
  } else {
    document.getElementById("threshold-controls").hidden=true;
    currentNetwork=activeMethod.network;
  }
  updateMethodPanels();
  render();
}
function thresholdDefault(method) {
  const value=Number(method.threshold ?? method.suggestedThreshold ?? method.policies.matcher.threshold ?? 0.12);
  return Number.isFinite(value)?value:0.12;
}
function setThresholdControls(value) {
  const formatted=formatThreshold(value);
  thresholdSlider.property("value",formatted);
  thresholdInput.property("value",formatted);
}
function formatThreshold(value) {
  return Number(value).toFixed(6).replace(/0+$/,"").replace(/\\.$/,"");
}
function updateSuggestedThresholdLabel() {
  const suggested=Number(activeMethod.suggestedThreshold);
  suggestedThresholdLabel.text(Number.isFinite(suggested)?formatThreshold(suggested):"n/a");
}
function useSuggestedThreshold() {
  if (!activeMethod.liveThreshold) return;
  const suggested=Number(activeMethod.suggestedThreshold);
  if (!Number.isFinite(suggested)) return;
  setThresholdControls(suggested);
  rebuildThresholdNetwork();
}
function rebuildThresholdNetwork() {
  if (!activeMethod.liveThreshold) return;
  const threshold=Number(thresholdInput.property("value"));
  currentNetwork=buildThresholdNetwork(activeMethod,threshold);
  updateMethodPanels();
  render();
}
function updateMethodPanels() {
  const network=currentNetwork;
  nodesAll=network.nodes.map(d=>({...d}));
  edgesAll=network.edges.map(d=>({...d}));
  document.getElementById("runs").textContent=network.statistics.runs;
  document.getElementById("observations").textContent=network.statistics.matched_observations;
  document.getElementById("spots").textContent=network.statistics.spots;
  document.getElementById("edges").textContent=network.statistics.edges;
  document.getElementById("transition-events").textContent=network.statistics.transition_events;
  document.getElementById("detector-type").textContent=activeMethod.policies.detector.type;
  document.getElementById("matcher-type").textContent=activeMethod.policies.matcher.type;
  document.getElementById("transition-type").textContent=activeMethod.policies.transitionPolicy.type;
  document.getElementById("detector-explain").textContent=activeMethod.policyExplanations.detector;
  document.getElementById("matcher-explain").textContent=activeMethod.policyExplanations.matcher;
  document.getElementById("transition-explain").textContent=activeMethod.policyExplanations.transitionPolicy;
  document.getElementById("node-color-explain").textContent=activeMethod.colorExplanation || "Mean scalar value of observations assigned to the spot.";
  updateEdgeVisualExplanation();
  limitInput.property("value",Math.min(nodeLimit,nodesAll.length)).attr("max",Math.max(nodesAll.length,1));
  selector.selectAll("option").remove();
  selector.append("option").attr("value","").text("None");
  nodesAll.forEach(node=>selector.append("option").attr("value",node.id).text(`${node.id}  stop=${node.w_stop} leave=${node.w_leave}`));
  document.dispatchEvent(new Event("obn-network-changed"));
}
function edgeWeightMode() {
  return singleRunAggregatedInput.property("checked") ? "run_count" : "event_count";
}
function edgeWeightLabel() {
  return edgeWeightMode()==="run_count" ? "Runs" : "Events";
}
function edgeWeight(edge) {
  return Number(edge[edgeWeightMode()] || 0);
}
function updateEdgeVisualExplanation() {
  const aggregated=singleRunAggregatedInput.property("checked");
  document.getElementById("edge-visual-explain").textContent=aggregated
    ? "Arrows follow observed temporal transitions between matched spots. Consecutive duplicate spots are collapsed, and edge width/opacity use run-incidence: each run contributes at most one count to an edge, even if it traverses that edge repeatedly. Turn this off to rebuild live-threshold edges from every adjacent step transition, including self-loops."
    : "Arrows follow observed temporal transitions between matched spots. In the live whole-population view, edges are rebuilt from every adjacent step transition, including self-loop transitions where consecutive generations stay in the same spot. Turn this on to collapse consecutive duplicate spots and weight edges by run-incidence.";
}
function buildThresholdNetwork(method,threshold) {
  const observations=method.observations || [];
  const representatives=[], members=[], matched=[];
  const cache=new Map(), centroidCache=new Map();
  const candidateLimit=Number(method.policies.matcher.candidate_limit || 24);
  observations.forEach(observation=>{
    let selected=-1, selectedDistance=Infinity;
    populationCandidates(observation,representatives,candidateLimit,centroidCache,method.policies.matcher).forEach(([representative,index,lowerBound])=>{
      if (lowerBound>threshold) return;
      const distance=populationEmd(observation,representative,cache,method.policies.matcher);
      if (distance<=threshold && distance<selectedDistance) {
        selected=index;
        selectedDistance=distance;
      }
    });
    if (selected<0) {
      selected=representatives.length;
      representatives.push(observation);
      members.push([]);
    }
    members[selected].push(observation);
    matched.push({...observation,spot_id:`spot-${String(selected+1).padStart(6,"0")}`});
  });
  const transitions=thresholdTransitions(matched,singleRunAggregatedInput.property("checked"));
  return aggregateThresholdNetwork(representatives,members,matched,transitions);
}
function populationCandidates(observation,representatives,candidateLimit,centroidCache,matcher) {
  const observationCentroid=populationCentroidForObservation(observation,centroidCache);
  const limit=candidateLimit<=0?representatives.length:Math.min(candidateLimit,representatives.length);
  return representatives.map((representative,index)=>[
    representative,
    index,
    centroidDistance(observationCentroid,populationCentroidForObservation(representative,centroidCache))/Number(matcher.coordinate_range||1)
  ]).sort((a,b)=>d3.ascending(a[2],b[2])||d3.ascending(a[1],b[1])).slice(0,limit);
}
function populationCentroidForObservation(observation,centroidCache) {
  const key=JSON.stringify(observation.state);
  if (centroidCache.has(key)) return centroidCache.get(key);
  const population=observation.population || [];
  if (!population.length) return [];
  const width=population[0].length;
  const centroid=Array(width).fill(0);
  population.forEach(individual=>individual.forEach((value,index)=>{centroid[index]+=Number(value);}));
  for (let index=0; index<centroid.length; index+=1) centroid[index]/=population.length;
  centroidCache.set(key,centroid);
  return centroid;
}
function centroidDistance(first,second) {
  if (first.length!==second.length) return Infinity;
  if (!first.length) return 0;
  let total=0;
  for (let index=0; index<first.length; index+=1) total+=Math.abs(first[index]-second[index]);
  return total/first.length;
}
function thresholdTransitions(matched,singleRunAggregated) {
  const byRun=d3.group(matched,d=>d.run_dir), transitions=[];
  for (const [runDir,items] of byRun) {
    const ordered=[...items].sort((a,b)=>d3.ascending(a.sequence_index,b.sequence_index)||d3.ascending(a.iteration,b.iteration)||d3.ascending(a.observation_id,b.observation_id));
    const sequence=singleRunAggregated
      ? ordered.filter((item,index)=>index===0 || ordered[index-1].spot_id!==item.spot_id)
      : ordered;
    for (let index=0; index<sequence.length-1; index+=1) {
      const source=sequence[index], target=sequence[index+1];
      if (singleRunAggregated && source.spot_id===target.spot_id) continue;
      transitions.push({run_dir:runDir,source:source.spot_id,target:target.spot_id});
    }
  }
  return transitions;
}
function aggregateThresholdNetwork(representatives,members,matched,transitions) {
  const nodes=[], edgeEvents=new Map(), edgeRuns=new Map(), matchedByRun=d3.group(matched,d=>d.run_dir), leavingByRun=new Map(), mergedCounts=new Map();
  transitions.forEach(transition=>{
    const key=`${transition.source}->${transition.target}`;
    edgeEvents.set(key,(edgeEvents.get(key)||0)+1);
    if (!edgeRuns.has(key)) edgeRuns.set(key,new Set());
    edgeRuns.get(key).add(transition.run_dir);
    if (!leavingByRun.has(transition.run_dir)) leavingByRun.set(transition.run_dir,new Set());
    leavingByRun.get(transition.run_dir).add(transition.source);
  });
  const stopCounts=new Map(), leaveCounts=new Map(), discoveryCounts=new Map();
  for (const [runDir,items] of matchedByRun) {
    const ordered=[...items].sort((a,b)=>d3.ascending(a.sequence_index,b.sequence_index)||d3.ascending(a.iteration,b.iteration)||d3.ascending(a.observation_id,b.observation_id));
    const terminal=ordered[ordered.length-1].spot_id;
    stopCounts.set(terminal,(stopCounts.get(terminal)||0)+1);
    new Set(ordered.map(item=>item.spot_id)).forEach(spot=>discoveryCounts.set(spot,(discoveryCounts.get(spot)||0)+1));
    (leavingByRun.get(runDir)||new Set()).forEach(spot=>leaveCounts.set(spot,(leaveCounts.get(spot)||0)+1));
    for (let index=0; index<ordered.length-1; index+=1) {
      if (ordered[index].spot_id===ordered[index+1].spot_id) {
        mergedCounts.set(ordered[index].spot_id,(mergedCounts.get(ordered[index].spot_id)||0)+1);
      }
    }
  }
  representatives.forEach((representative,index)=>{
    const spotId=`spot-${String(index+1).padStart(6,"0")}`;
    const values=members[index].map(item=>item.objective_value).filter(value=>Number.isFinite(value));
    nodes.push({
      id:spotId,
      representative_state:representative.state,
      observation_count:members[index].length,
      run_discovery_count:discoveryCounts.get(spotId)||0,
      w_stop:stopCounts.get(spotId)||0,
      w_leave:leaveCounts.get(spotId)||0,
      w_merged:mergedCounts.get(spotId)||0,
      objective:summarizeJs(values)
    });
  });
  const edges=[...edgeEvents.entries()].map(([key,count])=>{
    const [source,target]=key.split("->");
    return {source,target,event_count:count,run_count:edgeRuns.get(key).size};
  }).sort((a,b)=>d3.ascending(a.source,b.source)||d3.ascending(a.target,b.target));
  return {
    nodes,
    edges,
    statistics:{
      runs:matchedByRun.size,
      matched_observations:matched.length,
      transition_events:transitions.length,
      spots:nodes.length,
      edges:edges.length
    },
    semantics:DATA.network.semantics
  };
}
function summarizeJs(values) {
  if (!values.length) return {count:0};
  return {count:values.length,min:d3.min(values),max:d3.max(values),mean:d3.mean(values)};
}
function populationEmd(first,second,cache,matcher) {
  if (JSON.stringify(first.state)===JSON.stringify(second.state)) return 0;
  const firstKey=first.observation_id, secondKey=second.observation_id;
  const key=firstKey<secondKey?`${firstKey}|${secondKey}`:`${secondKey}|${firstKey}`;
  if (cache.has(key)) return cache.get(key);
  const firstPopulation=first.population || [], secondPopulation=second.population || [];
  const matrix=firstPopulation.map(left=>secondPopulation.map(right=>matcher.ground_distance==="normalized_l1"
    ? centroidDistance(left,right)/Number(matcher.coordinate_range||1)
    : normalizedHamming(left,right)));
  const distance=hungarianCost(matrix)/Math.max(firstPopulation.length,1);
  cache.set(key,distance);
  return distance;
}
function normalizedHamming(first,second) {
  if (!first.length) return 0;
  let different=0;
  for (let index=0; index<first.length; index+=1) if (first[index]!==second[index]) different+=1;
  return different/first.length;
}
function hungarianCost(cost) {
  const n=cost.length;
  if (!n) return 0;
  const u=Array(n+1).fill(0), v=Array(n+1).fill(0), p=Array(n+1).fill(0), way=Array(n+1).fill(0);
  for (let i=1; i<=n; i+=1) {
    p[0]=i;
    let j0=0;
    const minv=Array(n+1).fill(Infinity), used=Array(n+1).fill(false);
    do {
      used[j0]=true;
      const i0=p[j0];
      let delta=Infinity, j1=0;
      for (let j=1; j<=n; j+=1) {
        if (used[j]) continue;
        const cur=cost[i0-1][j-1]-u[i0]-v[j];
        if (cur<minv[j]) { minv[j]=cur; way[j]=j0; }
        if (minv[j]<delta) { delta=minv[j]; j1=j; }
      }
      for (let j=0; j<=n; j+=1) {
        if (used[j]) { u[p[j]]+=delta; v[j]-=delta; }
        else minv[j]-=delta;
      }
      j0=j1;
    } while (p[j0]!==0);
    do {
      const j1=way[j0];
      p[j0]=p[j1];
      j0=j1;
    } while (j0!==0);
  }
  return -v[0];
}
function rankNode(node) {
  return {
    terminal: Math.max(node.w_stop,node.w_leave),
    observations: node.observation_count,
    runs: node.run_discovery_count,
    id: node.id
  };
}
function compareRank(a,b) {
  const ra=rankNode(a), rb=rankNode(b);
  return d3.descending(ra.terminal,rb.terminal)
    || d3.descending(ra.observations,rb.observations)
    || d3.descending(ra.runs,rb.runs)
    || d3.ascending(ra.id,rb.id);
}
function stateText(state) {
  const text=JSON.stringify(state);
  return text.length>120?`${text.slice(0,117)}...`:text;
}
function objectiveValue(node) {
  const value=node.objective?.mean;
  return Number.isFinite(value)?value:null;
}
function render() {
  if (simulation) simulation.stop();
  svg.selectAll("*").remove();
  const width=svg.node().clientWidth, height=svg.node().clientHeight;
  const ranked=[...nodesAll].sort(compareRank);
  const nodes=ranked.slice(0,Math.min(nodeLimit,nodesAll.length)).map(d=>({...d}));
  const visible=new Set(nodes.map(d=>d.id));
  const links=edgesAll.filter(d=>visible.has(d.source)&&visible.has(d.target)).map(d=>({...d}));
  limitInput.property("value",nodes.length);
  const maxStop=d3.max(nodes,d=>d.w_stop)||1, maxLeave=d3.max(nodes,d=>d.w_leave)||1, maxEdge=d3.max(links,d=>edgeWeight(d))||1;
  const objectiveValues=nodes.map(objectiveValue).filter(value=>value!==null);
  const objectiveExtent=d3.extent(objectiveValues.length?objectiveValues:[0,1]);
  const minimize=!!DATA.settings.problem?.minimize;
  const colorScale=d3.scaleSequential().domain(objectiveExtent).interpolator(t=>d3.interpolateViridis(minimize?1-t:t));
  const nodeColor=d=>objectiveValue(d)===null?"#2563eb":colorScale(objectiveValue(d));
  const innerRadius=d=>d.w_stop>0?4+18*Math.sqrt(d.w_stop/maxStop):0;
  const outerRadius=d=>d.w_leave>0?7+23*Math.sqrt(d.w_leave/maxLeave):0;
  const glyphRadius=d=>Math.max(innerRadius(d),outerRadius(d),5);
  const collisionRadius=d=>glyphRadius(d)+8;
  const linkNodeId=node=>typeof node==="object"?node.id:node;
  const linkEndpoint=(d,side)=>{
    const source=d.source, target=d.target;
    const dx=target.x-source.x, dy=target.y-source.y, distance=Math.hypot(dx,dy);
    if (!distance) return side==="source"?source:target;
    const ux=dx/distance, uy=dy/distance;
    if (side==="source") {
      const radius=glyphRadius(source);
      return {x:source.x+ux*radius,y:source.y+uy*radius};
    }
    const radius=glyphRadius(target);
    return {x:target.x-ux*radius,y:target.y-uy*radius};
  };
  const linkPath=d=>{
    const source=d.source, target=d.target;
    if ((typeof source==="object"?source.id:source)===(typeof target==="object"?target.id:target)) {
      const radius=glyphRadius(source)+4;
      const loop=28+Math.min(28,edgeWeight(d));
      const x=source.x, y=source.y;
      return `M${x+radius},${y} C${x+radius+loop},${y-loop} ${x-radius-loop},${y-loop} ${x-radius},${y}`;
    }
    const start=linkEndpoint(d,"source"), end=linkEndpoint(d,"target");
    return `M${start.x},${start.y} L${end.x},${end.y}`;
  };
  const root=svg.append("g");
  zoomBehavior=d3.zoom().scaleExtent([.15,8]).on("zoom",event=>root.attr("transform",event.transform));
  svg.call(zoomBehavior).call(zoomBehavior.transform,d3.zoomIdentity);
  const defs=svg.append("defs");
  defs.append("marker").attr("id","obn-arrow").attr("viewBox","0 -5 10 10").attr("refX",10).attr("refY",0).attr("markerWidth",5).attr("markerHeight",5).attr("orient","auto").append("path").attr("d","M0,-5L10,0L0,5").attr("fill","#667085");
  const link=root.append("g").selectAll("path").data(links).join("path").attr("class","link").attr("marker-end","url(#obn-arrow)").attr("stroke-width",d=>.8+3.2*edgeWeight(d)/maxEdge).attr("stroke-opacity",d=>.2+.65*edgeWeight(d)/maxEdge).on("mousemove",(event,d)=>tooltip.style("display","block").style("left",`${event.clientX+12}px`).style("top",`${event.clientY+12}px`).html(`${linkNodeId(d.source)} -> ${linkNodeId(d.target)}<br>Displayed ${edgeWeightLabel()}: ${edgeWeight(d)}<br>Events: ${d.event_count}<br>Runs: ${d.run_count}`)).on("mouseleave",()=>tooltip.style("display","none"));
  const valueLabel=activeMethod.valueLabel || "Scalar value";
  const node=root.append("g").selectAll("g").data(nodes).join("g").attr("class","node").on("mousemove",(event,d)=>tooltip.style("display","block").style("left",`${event.clientX+12}px`).style("top",`${event.clientY+12}px`).html(`${d.id}<br>State: ${stateText(d.representative_state)}<br>${valueLabel} mean: ${d.objective.mean ?? "n/a"}<br>Observations: ${d.observation_count}<br>Runs discovered: ${d.run_discovery_count}<br>w_stop: ${d.w_stop}<br>w_leave: ${d.w_leave}<br>w_merged: ${d.w_merged ?? 0}`)).on("mouseleave",()=>tooltip.style("display","none"));
  node.append("circle").attr("class","node-outer").attr("r",outerRadius).attr("fill",nodeColor).attr("stroke-opacity",d=>d.w_leave>0?1:0).attr("fill-opacity",d=>d.w_leave>0?.22:0);
  node.append("circle").attr("class","node-inner").attr("r",innerRadius).attr("fill",nodeColor).attr("stroke-opacity",d=>d.w_stop>0?1:0).attr("fill-opacity",d=>d.w_stop>0?.92:0);
  const forceLinks=links.filter(d=>linkNodeId(d.source)!==linkNodeId(d.target));
  simulation=d3.forceSimulation(nodes).randomSource(d3.randomLcg(.42)).force("link",d3.forceLink(forceLinks).id(d=>d.id).distance(100).strength(.3)).force("charge",d3.forceManyBody().strength(-220)).force("center",d3.forceCenter(width/2,height/2)).force("collision",d3.forceCollide().radius(collisionRadius)).on("tick",()=>{link.attr("d",linkPath);node.attr("transform",d=>`translate(${d.x},${d.y})`);});
  node.call(d3.drag().on("start",(event,d)=>{if(!event.active)simulation.alphaTarget(.3).restart();d.fx=d.x;d.fy=d.y;}).on("drag",(event,d)=>{d.fx=event.x;d.fy=event.y;}).on("end",(event,d)=>{if(!event.active)simulation.alphaTarget(0);d.fx=null;d.fy=null;}));
  applyHighlight();
}
function applyHighlight() {
  const selected=selector.property("value");
  if (!selected) {
    svg.selectAll(".node,.link").classed("dim",false);
    return;
  }
  svg.selectAll(".node").classed("dim",d=>d.id!==selected);
  svg.selectAll(".link").classed("dim",d=> {
    const source=typeof d.source==="object"?d.source.id:d.source;
    const target=typeof d.target==="object"?d.target.id:d.target;
    return source!==selected && target!==selected;
  });
}
selectMethod(0);
</script>
</body>
</html>
"""
