"""Approximate local optima network analyzers.

The LON analyzers separate basin assignment from graph construction. Basin
assignment decides which sampled solution represents the inferred basin for
each sampled solution; graph construction then counts transitions or
neighborhood adjacencies between those basin representatives.

Pass a basin assignment object to choose how sampled solutions are mapped to
inferred basin representatives:

    SampleOnlyApproximateLONAnalyzer(
        basin_assignment=KNearestBestWalkBasinAssignment(neighborhood_size=8),
    )

    ObjectiveSampledApproximateLONAnalyzer(
        basin_assignment=RadiusBestWalkBasinAssignment(radius=1.5),
    )

If no basin assignment is provided, analyzers use
KNearestBestWalkBasinAssignment with the analyzer's neighborhood_size value.

Available basin assignment behaviors:

* KNearestBestWalkBasinAssignment(neighborhood_size=12): for each sample, find
  the k nearest sampled neighbors, move to the best objective value among the
  current sample and those neighbors, and repeat until an attractor is reached.
  This preserves the historical analyzer behavior and is the default.
* RadiusBestWalkBasinAssignment(radius): for each sample, consider every
  sampled neighbor within the supplied Euclidean radius, move to the best
  objective value among the current sample and those neighbors, and repeat
  until an attractor is reached. Samples with no neighbors inside the radius
  can become singleton basins.
* SGDFiniteDifferenceBasinAssignment(endpoint_epsilon): for each sample, run a
  deterministic finite-difference gradient descent/ascent on the underlying
  problem and merge endpoints within the supplied epsilon into inferred basins.

The analyzer-level neighborhood_size field is kept for backward compatibility.
When basin_assignment is omitted, it configures the default k-nearest basin
assignment. In ObjectiveSampledApproximateLONAnalyzer it is also used to
construct edges between nearby inferred basins. Pass
basin_assignment_strategies="all" to render the predefined k-nearest, radius,
and SGD endpoint assignment strategies side by side.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.experiment import Experiment, JsonDict

from .base import Analyzer, AnalyzerLevel
from .common import completed_run_dirs
from .pca import (
    load_trace_steps,
    pad_sample,
    project_centered,
    project_with_pca,
    samples_by_step,
    write_metadata,
)

import matplotlib.pyplot as plt

__all__ = [
    "BasinAssignment",
    "ExperimentSampledApproximateLONAnalyzer",
    "KNearestBestWalkBasinAssignment",
    "MultiObjectiveSampledApproximateLONAnalyzer",
    "ObjectiveSampledApproximateLONAnalyzer",
    "ParetoDominanceNeighborComparison",
    "RadiusBestWalkBasinAssignment",
    "SampleOnlyApproximateLONAnalyzer",
    "SGDFiniteDifferenceBasinAssignment",
]


@dataclass(frozen=True)
class BasinAssignmentResult:
    """Basin assignment plus explicit basin representative solutions."""

    basin_indices: np.ndarray
    representative_matrix: np.ndarray
    representative_values: np.ndarray
    metadata: JsonDict
    limitation: str


class BasinAssignment(Protocol):
    """Assign sampled solutions to inferred basin representative indices."""

    def assign(
        self,
        matrix: np.ndarray,
        values: np.ndarray,
        minimize: bool,
        problem: Any | None = None,
    ) -> np.ndarray | BasinAssignmentResult:
        """Return one basin representative sample index for each sample."""

    def metadata(self, matrix: np.ndarray) -> JsonDict:
        """Return reproducibility metadata for this basin assignment."""

    def limitation(self, sample_source: str) -> str:
        """Return a human-readable limitation statement for analyzer metadata."""


class MultiObjectiveNeighborComparison(Protocol):
    """Choose the next sample in a multi-objective neighborhood walk."""

    def choose(
        self,
        current: int,
        candidates: np.ndarray,
        objective_values: np.ndarray,
        objectives_minimize: list[bool],
        pareto_layers: np.ndarray,
    ) -> int:
        """Return the chosen sample index, or current when the walk stops."""

    def metadata(self) -> JsonDict:
        """Return reproducibility metadata for the comparison policy."""


@dataclass(frozen=True)
class ParetoDominanceNeighborComparison:
    """Move only to a sampled neighbor that strictly Pareto-dominates current."""

    def choose(
        self,
        current: int,
        candidates: np.ndarray,
        objective_values: np.ndarray,
        objectives_minimize: list[bool],
        pareto_layers: np.ndarray,
    ) -> int:
        from .multiobjective import comparable_objective_values, dominates_objectives

        dominating = [
            int(candidate)
            for candidate in candidates
            if int(candidate) != current
            and dominates_objectives(
                objective_values[int(candidate)],
                objective_values[current],
                objectives_minimize,
            )
        ]
        if not dominating:
            return current
        comparable = comparable_objective_values(
            objective_values,
            objectives_minimize,
        )
        return min(
            dominating,
            key=lambda index: (
                int(pareto_layers[index]),
                tuple(float(value) for value in comparable[index]),
                index,
            ),
        )

    def metadata(self) -> JsonDict:
        return {
            "type": "pareto_dominance",
            "tie_break": "pareto_layer_then_lexicographic_objectives_then_index",
        }


@dataclass(frozen=True)
class KNearestBestWalkBasinAssignment:
    """Follow best objective values through k-nearest sampled neighbors."""

    neighborhood_size: int = 12

    def assign(
        self,
        matrix: np.ndarray,
        values: np.ndarray,
        minimize: bool,
        problem: Any | None = None,
    ) -> np.ndarray:
        if len(matrix) == 0:
            return np.array([], dtype=int)
        if len(matrix) == 1:
            return np.array([0], dtype=int)

        neighbor_count = self.effective_neighborhood_size(matrix)
        best_neighbors = np.empty(len(matrix), dtype=int)
        for index, sample in enumerate(matrix):
            distances = np.linalg.norm(matrix - sample, axis=1)
            distances[index] = np.inf
            nearest = np.argpartition(distances, neighbor_count - 1)[:neighbor_count]
            candidates = np.concatenate(([index], nearest))
            best_neighbors[index] = best_index(candidates, values, minimize)

        basins = np.empty(len(matrix), dtype=int)
        for index in range(len(matrix)):
            basins[index] = follow_best_neighbor(index, best_neighbors)
        return basins

    def effective_neighborhood_size(self, matrix: np.ndarray) -> int:
        if len(matrix) <= 1:
            return 0
        return max(1, min(self.neighborhood_size, len(matrix) - 1))

    def metadata(self, matrix: np.ndarray) -> JsonDict:
        return {
            "type": "knn_best_walk",
            "neighborhood_size": self.neighborhood_size,
            "effective_neighborhood_size": self.effective_neighborhood_size(matrix),
        }

    def limitation(self, sample_source: str) -> str:
        return (
            "Local optima and basins are inferred by repeatedly following the "
            f"best objective value among k-nearest neighbors within {sample_source}."
        )


@dataclass(frozen=True)
class RadiusBestWalkBasinAssignment:
    """Follow best objective values through sampled neighbors within a radius."""

    radius: float

    def assign(
        self,
        matrix: np.ndarray,
        values: np.ndarray,
        minimize: bool,
        problem: Any | None = None,
    ) -> np.ndarray:
        if self.radius < 0:
            raise ValueError("radius must be non-negative.")
        if len(matrix) == 0:
            return np.array([], dtype=int)
        if len(matrix) == 1:
            return np.array([0], dtype=int)

        best_neighbors = np.empty(len(matrix), dtype=int)
        for index, sample in enumerate(matrix):
            distances = np.linalg.norm(matrix - sample, axis=1)
            distances[index] = np.inf
            nearby = np.flatnonzero(distances <= self.radius)
            candidates = np.concatenate(([index], nearby))
            best_neighbors[index] = best_index(candidates, values, minimize)

        basins = np.empty(len(matrix), dtype=int)
        for index in range(len(matrix)):
            basins[index] = follow_best_neighbor(index, best_neighbors)
        return basins

    def metadata(self, matrix: np.ndarray) -> JsonDict:
        if len(matrix) <= 1:
            samples_without_neighbors = len(matrix)
        else:
            samples_without_neighbors = 0
            for index, sample in enumerate(matrix):
                distances = np.linalg.norm(matrix - sample, axis=1)
                distances[index] = np.inf
                if not np.any(distances <= self.radius):
                    samples_without_neighbors += 1
        return {
            "type": "radius_best_walk",
            "radius": float(self.radius),
            "samples_without_radius_neighbors": int(samples_without_neighbors),
        }

    def limitation(self, sample_source: str) -> str:
        return (
            "Local optima and basins are inferred by repeatedly following the "
            "best objective value among sampled neighbors within radius "
            f"{self.radius} in {sample_source}."
        )


@dataclass(frozen=True)
class SGDFiniteDifferenceBasinAssignment:
    """Assign basins by descending from each sample with finite-difference SGD."""

    learning_rate: float = 0.2
    finite_difference_step: float = 1e-3
    halt_step_threshold: float = 1e-3
    endpoint_epsilon: float = 1.0
    max_steps: int = 120
    gradient_batch_size: int | None = None

    def assign(
        self,
        matrix: np.ndarray,
        values: np.ndarray,
        minimize: bool,
        problem: Any | None = None,
    ) -> BasinAssignmentResult:
        if problem is None or not hasattr(problem, "evaluate"):
            raise ValueError("SGD basin assignment requires an evaluable problem.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if self.finite_difference_step <= 0.0:
            raise ValueError("finite_difference_step must be positive.")
        if self.halt_step_threshold < 0.0:
            raise ValueError("halt_step_threshold must be non-negative.")
        if self.endpoint_epsilon < 0.0:
            raise ValueError("endpoint_epsilon must be non-negative.")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive.")

        lower, upper = bounds_for_problem(problem, matrix.shape[1])
        endpoints = np.vstack(
            [
                self.descend(
                    problem,
                    np.asarray(sample, dtype=float),
                    minimize=minimize,
                    lower=lower,
                    upper=upper,
                    seed=sample_index,
                )
                for sample_index, sample in enumerate(matrix)
            ]
        )
        basin_indices, representatives = cluster_endpoints(
            endpoints,
            epsilon=self.endpoint_epsilon,
        )
        representative_values = evaluate_recorded_samples(problem, representatives)
        return BasinAssignmentResult(
            basin_indices=basin_indices,
            representative_matrix=representatives,
            representative_values=representative_values,
            metadata=self.metadata(matrix),
            limitation=self.limitation("finite-difference SGD endpoints"),
        )

    def descend(
        self,
        problem: Any,
        start: np.ndarray,
        minimize: bool,
        lower: np.ndarray,
        upper: np.ndarray,
        seed: int,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        current = np.clip(start.copy(), lower, upper)
        for _ in range(self.max_steps):
            gradient = self.estimate_gradient(problem, current, rng, lower, upper)
            direction = -gradient if minimize else gradient
            candidate = np.clip(current + self.learning_rate * direction, lower, upper)
            step_norm = float(np.linalg.norm(candidate - current))
            current = candidate
            if step_norm <= self.halt_step_threshold:
                break
        return current

    def estimate_gradient(
        self,
        problem: Any,
        current: np.ndarray,
        rng: np.random.Generator,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> np.ndarray:
        dimensions = np.arange(current.size)
        if self.gradient_batch_size is not None and self.gradient_batch_size < current.size:
            dimensions = rng.choice(
                dimensions,
                size=max(1, self.gradient_batch_size),
                replace=False,
            )

        gradient = np.zeros_like(current, dtype=float)
        for dimension in dimensions:
            forward = current.copy()
            backward = current.copy()
            forward[dimension] = min(
                upper[dimension],
                forward[dimension] + self.finite_difference_step,
            )
            backward[dimension] = max(
                lower[dimension],
                backward[dimension] - self.finite_difference_step,
            )
            denominator = forward[dimension] - backward[dimension]
            if denominator == 0.0:
                continue
            gradient[dimension] = (
                float(problem.evaluate(forward)) - float(problem.evaluate(backward))
            ) / denominator
        return gradient

    def metadata(self, matrix: np.ndarray) -> JsonDict:
        return {
            "type": "finite_difference_sgd_endpoint",
            "learning_rate": self.learning_rate,
            "finite_difference_step": self.finite_difference_step,
            "halt_step_threshold": self.halt_step_threshold,
            "endpoint_epsilon": self.endpoint_epsilon,
            "max_steps": self.max_steps,
            "gradient_batch_size": self.gradient_batch_size,
        }

    def limitation(self, sample_source: str) -> str:
        return (
            "Local optima and basins are inferred by running deterministic "
            "finite-difference SGD from each sampled point until the step norm is "
            f"at most {self.halt_step_threshold}; endpoints within epsilon "
            f"{self.endpoint_epsilon} are merged into one basin."
        )


@dataclass
class SampleOnlyApproximateLONAnalyzer(Analyzer):
    name: str = "sample_only_approximate_lon"
    level: AnalyzerLevel = "experiment"
    output_filename: str = "sample_only_approximate_lon.png"
    basin_count_filename: str = "sample_only_approximate_lon_basin_counts.png"
    html_filename: str = "sample_only_approximate_lon_interactive.html"
    graph_filename: str = "sample_only_approximate_lon_graph.json"
    samples_filename: str = "sample_only_approximate_lon_samples.jsonl"
    neighborhood_size: int = 12
    basin_assignment: BasinAssignment | None = None
    adjacency_radius: float | list[float] | None = None
    basin_assignment_strategies: list[BasinAssignment] | str | None = None
    sgd_endpoint_epsilons: list[float] | tuple[float, ...] = (1.0, 50.0, 150.0)
    max_visualized_nodes: int = 150
    dpi: int = 140

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        raise NotImplementedError(
            "SampleOnlyApproximateLONAnalyzer is an experiment-level analyzer."
        )

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        analysis_dir = experiment_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = analysis_dir / f"{self.name}.json"

        problem = getattr(experiment, "problem", None)
        if problem is None or not hasattr(problem, "evaluate"):
            write_metadata(
                metadata_path,
                self.skipped("Experiment does not expose an evaluable problem."),
            )
            return

        run_data, samples = collect_run_samples(experiment_dir)
        if not samples:
            write_metadata(
                metadata_path,
                self.skipped("No completed runs with numeric current_solutions found."),
            )
            return

        width = max(sample.shape[0] for sample in samples)
        raw_matrix = np.vstack([pad_sample(sample, width) for sample in samples])
        matrix, sample_to_unique = unique_sample_matrix(raw_matrix)
        values = evaluate_recorded_samples(problem, matrix)
        minimize = bool(getattr(problem, "minimize", True))
        if self.basin_assignment_strategies is not None or isinstance(
            self.adjacency_radius,
            (list, tuple),
        ):
            self.analyze_assignment_series(
                problem,
                experiment_dir,
                analysis_dir,
                metadata_path,
                run_data,
                raw_matrix,
                sample_to_unique,
                matrix,
                values,
                minimize,
                width,
            )
            return

        basin_assignment = self.resolved_basin_assignment()
        assignment = resolve_basin_assignment(
            basin_assignment,
            matrix,
            values,
            minimize=minimize,
            problem=problem,
            sample_source="the observed sample cloud",
        )
        node_data, edge_counts = build_lon_graph(
            run_data,
            sample_to_unique,
            assignment.basin_indices,
            values,
            assignment.representative_values,
            minimize=minimize,
        )

        if not node_data:
            write_metadata(
                metadata_path,
                self.skipped("No LON nodes could be inferred."),
            )
            return

        projection, basis, center, variance = project_with_pca(matrix)
        representative_projection = project_representatives(
            assignment.representative_matrix,
            basis,
            center,
        )
        output_path = analysis_dir / self.output_filename
        graph_path = analysis_dir / self.graph_filename
        write_lon_graph(
            graph_path,
            node_data,
            edge_counts,
            assignment.representative_matrix,
        )
        visualized_node_ids = select_visualized_nodes(
            node_data,
            edge_counts,
            max_nodes=self.max_visualized_nodes,
            minimize=minimize,
        )
        save_lon_plot(
            node_data,
            edge_counts,
            representative_projection,
            output_path,
            title=f"{experiment_dir.name}: sample-only approximate LON",
            minimize=minimize,
            visualized_node_ids=visualized_node_ids,
            footer=(
                "Sample-only approximation: no new objective points sampled. "
                f"Showing {len(visualized_node_ids)} of "
                f"{len(node_data)} inferred nodes."
            ),
            dpi=self.dpi,
        )
        write_metadata(
            metadata_path,
            {
                "status": "complete",
                "output": str(output_path.relative_to(experiment_dir)),
                "graph_output": str(graph_path.relative_to(experiment_dir)),
                "runs": len(run_data),
                "samples": int(raw_matrix.shape[0]),
                "unique_samples": int(matrix.shape[0]),
                "nodes": len(node_data),
                "visualized_nodes": len(visualized_node_ids),
                "edges": len(edge_counts),
                "neighborhood_size": min(self.neighborhood_size, len(samples) - 1),
                "basin_assignment": assignment.metadata,
                "max_visualized_nodes": self.max_visualized_nodes,
                "optimization": "minimize" if minimize else "maximize",
                "original_dimension": int(width),
                "pca_center": center.tolist(),
                "pca_components": basis.tolist(),
                "explained_variance": variance.tolist(),
                "limitations": [
                    "This is a sample-only approximate local optima network.",
                    (
                        "It does not sample any new points; it only evaluates "
                        "objective values for points already recorded in runs."
                    ),
                    assignment.limitation,
                    (
                        "Edges represent observed transitions between inferred "
                        "basins in recorded run traces."
                    ),
                    (
                        "The PNG visualizes a ranked subset of nodes when the "
                        "approximate graph is large; JSON metadata keeps full counts."
                    ),
                ],
            },
        )

    def analyze_assignment_series(
        self,
        problem: Any,
        experiment_dir: Path,
        analysis_dir: Path,
        metadata_path: Path,
        run_data: list[dict[str, Any]],
        raw_matrix: np.ndarray,
        sample_to_unique: np.ndarray,
        matrix: np.ndarray,
        values: np.ndarray,
        minimize: bool,
        width: int,
    ) -> None:
        projection, basis, center, variance = project_with_pca(matrix)
        panels: list[dict[str, Any]] = []
        panel_metadata = []
        for spec in self.resolved_assignment_strategy_specs(matrix):
            assignment = resolve_basin_assignment(
                spec["assignment"],
                matrix,
                values,
                minimize=minimize,
                problem=problem,
                sample_source="the observed run sample cloud",
            )
            node_data, edge_counts = build_lon_graph(
                run_data,
                sample_to_unique,
                assignment.basin_indices,
                values,
                assignment.representative_values,
                minimize=minimize,
            )
            for node_id, data in node_data.items():
                data["solution"] = assignment.representative_matrix[
                    int(data["sample_index"])
                ]
            if not node_data:
                continue

            representative_projection = project_representatives(
                assignment.representative_matrix,
                basis,
                center,
            )
            visualized_node_ids = select_visualized_nodes(
                node_data,
                edge_counts,
                max_nodes=self.max_visualized_nodes,
                minimize=minimize,
            )
            suffix = spec["suffix"]
            graph_path = analysis_dir / (
                f"{Path(self.graph_filename).stem}_{suffix}"
                f"{Path(self.graph_filename).suffix}"
            )
            samples_path = analysis_dir / (
                f"{Path(self.samples_filename).stem}_{suffix}"
                f"{Path(self.samples_filename).suffix}"
            )
            write_lon_graph(
                graph_path,
                node_data,
                edge_counts,
                assignment.representative_matrix,
            )
            write_sampled_lon_points(
                samples_path,
                raw_matrix,
                sample_to_unique,
                matrix,
                values,
                assignment.basin_indices,
                assignment.representative_matrix,
            )
            footer = (
                "Sample-only approximation: no new objective points sampled.\n"
                f"Coverage: showing {len(visualized_node_ids)} of "
                f"{len(node_data)} inferred basins. Strategy: {spec['label']}.\n"
                "Position: basin representative in shared PCA coordinates. "
                "Color: representative objective value (yellow is better).\n"
                "Size: assigned unique run samples, relative to the largest "
                "displayed basin. Edges are observed transitions between the "
                "best current basin in consecutive run trace frames."
            )
            panels.append(
                {
                    "radius": float(spec["radius"]) if spec["radius"] is not None else None,
                    "label": spec["label"],
                    "node_data": node_data,
                    "edge_counts": edge_counts,
                    "projection": representative_projection,
                    "visualized_node_ids": visualized_node_ids,
                    "title": (
                        f"{experiment_dir.name}: sample-only approximate "
                        f"LON ({spec['label']})"
                    ),
                    "footer": footer,
                }
            )
            panel_metadata.append(
                {
                    "label": spec["label"],
                    "radius": (
                        float(spec["radius"])
                        if spec["radius"] is not None
                        else None
                    ),
                    "basin_assignment": assignment.metadata,
                    "nodes": len(node_data),
                    "visualized_nodes": len(visualized_node_ids),
                    "edges": len(edge_counts),
                    "graph_output": str(graph_path.relative_to(experiment_dir)),
                    "samples_output": str(samples_path.relative_to(experiment_dir)),
                }
            )

        if not panels:
            write_metadata(
                metadata_path,
                self.skipped("No LON nodes could be inferred."),
            )
            return

        output_path = analysis_dir / self.output_filename
        html_path = analysis_dir / self.html_filename
        basin_count_path = analysis_dir / self.basin_count_filename
        save_lon_plot_stack(
            panels,
            projection,
            output_path,
            minimize=minimize,
            dpi=self.dpi,
        )
        save_basin_count_plot(
            [str(panel["label"]) for panel in panel_metadata],
            [int(panel["nodes"]) for panel in panel_metadata],
            basin_count_path,
            title=f"{experiment_dir.name}: run-sampled inferred basins by assignment",
            dpi=self.dpi,
        )
        write_lon_radius_html(
            html_path,
            panels,
            minimize=minimize,
            experiment_name=experiment_dir.name,
            sample_count=int(raw_matrix.shape[0]),
            sample_seed=-1,
            solution_dimension=width,
            max_visualized_nodes=self.max_visualized_nodes,
            basin_count_filename=self.basin_count_filename,
            view_label="run-sampled LON",
            adjacency_description=(
                "Basins are inferred from the unique solutions observed in run "
                "traces. Edges are observed transitions between the inferred "
                "basin of each trace frame's best current solution."
            ),
            arrow_description=(
                "Each arrow records an observed transition from the previous "
                "trace-frame basin to the next trace-frame basin. Width and "
                "opacity encode transition count."
            ),
            population_shape=problem_population_shape(problem),
        )
        write_metadata(
            metadata_path,
            {
                "status": "complete",
                "output": str(output_path.relative_to(experiment_dir)),
                "html_output": str(html_path.relative_to(experiment_dir)),
                "basin_count_output": str(
                    basin_count_path.relative_to(experiment_dir)
                ),
                "runs": len(run_data),
                "samples": int(raw_matrix.shape[0]),
                "unique_samples": int(matrix.shape[0]),
                "assignment_panels": panel_metadata,
                "max_visualized_nodes": self.max_visualized_nodes,
                "optimization": "minimize" if minimize else "maximize",
                "original_dimension": int(width),
                "pca_center": center.tolist(),
                "pca_components": basis.tolist(),
                "explained_variance": variance.tolist(),
                "limitations": [
                    "This is a sample-only approximate local optima network.",
                    "It uses only completed run trace samples and samples no new objective points.",
                    "Edges represent observed run-trace transitions, not geometric neighborhood adjacency.",
                    "All panels use the same observed samples and PCA projection.",
                ],
            },
        )

    def resolved_basin_assignment(self) -> BasinAssignment:
        if self.basin_assignment is not None:
            return self.basin_assignment
        return KNearestBestWalkBasinAssignment(
            neighborhood_size=self.neighborhood_size
        )

    def resolved_assignment_strategy_specs(
        self,
        matrix: np.ndarray,
    ) -> list[dict[str, Any]]:
        return resolved_assignment_strategy_specs(
            matrix=matrix,
            basin_assignment_strategies=self.basin_assignment_strategies,
            neighborhood_size=self.neighborhood_size,
            adjacency_radius=self.adjacency_radius,
            sgd_endpoint_epsilons=self.sgd_endpoint_epsilons,
        )

    def skipped(self, reason: str) -> JsonDict:
        return {
            "status": "skipped",
            "reason": reason,
            "limitations": [
                (
                    "This analyzer requires completed runs with numeric vector "
                    "current_solutions and an evaluable experiment problem."
                )
            ],
        }


@dataclass
class ObjectiveSampledApproximateLONAnalyzer(Analyzer):
    name: str = "objective_sampled_approximate_lon"
    level: AnalyzerLevel = "setup"
    output_filename: str = "objective_sampled_approximate_lon.png"
    basin_count_filename: str = "objective_sampled_approximate_lon_basin_counts.png"
    html_filename: str = "objective_sampled_approximate_lon_interactive.html"
    graph_filename: str = "objective_sampled_approximate_lon_graph.json"
    samples_filename: str = "objective_sampled_approximate_lon_samples.jsonl"
    sample_count: int = 2000
    sample_seed: int = 24681357
    neighborhood_size: int = 12
    adjacency_radius: float | list[float] | None = None
    basin_assignment: BasinAssignment | None = None
    basin_assignment_strategies: list[BasinAssignment] | str | None = None
    sgd_endpoint_epsilons: list[float] | tuple[float, ...] = (1.0, 50.0, 150.0)
    max_visualized_nodes: int = 150
    dpi: int = 140

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        raise NotImplementedError(
            "ObjectiveSampledApproximateLONAnalyzer is a setup-level analyzer."
        )

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        raise NotImplementedError(
            "ObjectiveSampledApproximateLONAnalyzer is a setup-level analyzer."
        )

    def analyze_setup(self, experiment: Experiment, experiment_dir: Path) -> None:
        analysis_dir = experiment_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = analysis_dir / f"{self.name}.json"

        problem = getattr(experiment, "problem", None)
        if problem is None or not hasattr(problem, "evaluate"):
            write_metadata(
                metadata_path,
                self.skipped("Experiment does not expose an evaluable problem."),
            )
            return
        if not hasattr(problem, "sample_solution"):
            write_metadata(
                metadata_path,
                self.skipped("Experiment problem does not expose sample_solution()."),
            )
            return
        if self.sample_count <= 0:
            write_metadata(
                metadata_path,
                self.skipped("sample_count must be positive."),
            )
            return

        rng = np.random.default_rng(self.sample_seed)
        samples = [
            np.asarray(problem.sample_solution(rng), dtype=float).reshape(-1)
            for _ in range(self.sample_count)
        ]
        width = max(sample.shape[0] for sample in samples)
        raw_matrix = np.vstack([pad_sample(sample, width) for sample in samples])
        matrix, sample_to_unique = unique_sample_matrix(raw_matrix)
        values = evaluate_recorded_samples(problem, matrix)
        minimize = bool(getattr(problem, "minimize", True))
        if self.basin_assignment_strategies is not None or isinstance(
            self.adjacency_radius,
            (list, tuple),
        ):
            self.analyze_radius_series(
                problem,
                experiment_dir,
                analysis_dir,
                metadata_path,
                raw_matrix,
                sample_to_unique,
                matrix,
                values,
                minimize,
                width,
            )
            return
        basin_assignment = self.resolved_basin_assignment()
        assignment = resolve_basin_assignment(
            basin_assignment,
            matrix,
            values,
            minimize=minimize,
            problem=problem,
            sample_source="the generated sample cloud",
        )
        node_data, edge_counts = build_neighbor_lon_graph(
            matrix,
            assignment.basin_indices,
            values,
            assignment.representative_values,
            minimize=minimize,
            neighborhood_size=self.neighborhood_size,
            adjacency_radius=self.adjacency_radius,
        )

        if not node_data:
            write_metadata(
                metadata_path,
                self.skipped("No LON nodes could be inferred."),
            )
            return

        projection, basis, center, variance = project_with_pca(matrix)
        representative_projection = project_representatives(
            assignment.representative_matrix,
            basis,
            center,
        )
        output_path = analysis_dir / self.output_filename
        graph_path = analysis_dir / self.graph_filename
        samples_path = analysis_dir / self.samples_filename
        write_lon_graph(
            graph_path,
            node_data,
            edge_counts,
            assignment.representative_matrix,
        )
        write_sampled_lon_points(
            samples_path,
            raw_matrix,
            sample_to_unique,
            matrix,
            values,
            assignment.basin_indices,
            assignment.representative_matrix,
        )
        visualized_node_ids = select_visualized_nodes(
            node_data,
            edge_counts,
            max_nodes=self.max_visualized_nodes,
            minimize=minimize,
        )
        if self.adjacency_radius is None:
            effective_edge_neighborhood_size = min(
                self.neighborhood_size,
                max(len(matrix) - 1, 0),
            )
            adjacency_description = (
                f"Neighborhood setting: neighborhood_size={self.neighborhood_size}; "
                f"effective k={effective_edge_neighborhood_size} for this sample "
                "cloud. Cross-basin neighbor incidences create edges."
            )
        else:
            adjacency_description = (
                f"Neighborhood setting: radius={self.adjacency_radius:g}; all "
                "samples within that Euclidean distance are neighbors. "
                "Cross-basin neighbor incidences create edges."
            )
        save_lon_plot(
            node_data,
            edge_counts,
            representative_projection,
            output_path,
            title=f"{experiment_dir.name}: objective-sampled approximate LON",
            minimize=minimize,
            visualized_node_ids=visualized_node_ids,
            footer=(
                "Objective-sampled approximation: the analyzer generated the "
                f"sample cloud using seed {self.sample_seed}.\n"
                f"Coverage: showing {len(visualized_node_ids)} of "
                f"{len(node_data)} inferred basins.\n"
                "Position: each node is a basin representative, projected onto "
                "the first two principal components\n"
                "of the sampled solutions. Color: objective value at the "
                "representative (see color bar; yellow is better).\n"
                "Size: number of unique samples assigned to the basin, scaled "
                "relative to the largest displayed basin.\n"
                "Adjacency: for each unique sample, the analyzer selects its "
                "nearest samples by Euclidean distance in solution space.\n"
                f"{adjacency_description}\n"
                "Arrows point from worse to better objective value. Thicker, more "
                "opaque arrows represent larger incidence counts."
            ),
            dpi=self.dpi,
            footer_below_plot=True,
        )
        write_metadata(
            metadata_path,
            {
                "status": "complete",
                "output": str(output_path.relative_to(experiment_dir)),
                "graph_output": str(graph_path.relative_to(experiment_dir)),
                "samples_output": str(samples_path.relative_to(experiment_dir)),
                "samples": int(raw_matrix.shape[0]),
                "unique_samples": int(matrix.shape[0]),
                "sample_seed": self.sample_seed,
                "nodes": len(node_data),
                "visualized_nodes": len(visualized_node_ids),
                "edges": len(edge_counts),
                "neighborhood_size": min(self.neighborhood_size, len(samples) - 1),
                "adjacency_radius": self.adjacency_radius,
                "basin_assignment": assignment.metadata,
                "max_visualized_nodes": self.max_visualized_nodes,
                "optimization": "minimize" if minimize else "maximize",
                "original_dimension": int(width),
                "pca_center": center.tolist(),
                "pca_components": basis.tolist(),
                "explained_variance": variance.tolist(),
                "limitations": [
                    (
                        "This is an objective-sampled approximate local optima "
                        "network."
                    ),
                    (
                        "It intentionally disregards run trace samples and "
                        "generates deterministic analyzer samples instead."
                    ),
                    (
                        "Generated samples and objective values are saved in "
                        "the companion JSONL file."
                    ),
                    assignment.limitation,
                    (
                        "Edges represent neighborhood adjacencies between "
                        "different inferred basins."
                    ),
                    (
                        "The PNG visualizes a ranked subset of nodes when the "
                        "approximate graph is large; JSON metadata keeps full counts."
                    ),
                ],
            },
        )

    def analyze_radius_series(
        self,
        problem: Any,
        experiment_dir: Path,
        analysis_dir: Path,
        metadata_path: Path,
        raw_matrix: np.ndarray,
        sample_to_unique: np.ndarray,
        matrix: np.ndarray,
        values: np.ndarray,
        minimize: bool,
        width: int,
        sample_source: str = "generated",
        sample_seed: int | None = None,
        run_count: int | None = None,
    ) -> None:
        radii = self.resolved_radii(matrix)
        if not radii:
            raise ValueError("adjacency_radius list must not be empty.")
        if any(radius < 0 for radius in radii):
            raise ValueError("adjacency radii must be non-negative.")

        projection, basis, center, variance = project_with_pca(matrix)
        panels: list[dict[str, Any]] = []
        panel_metadata = []
        for spec in self.resolved_assignment_strategy_specs(matrix):
            basin_assignment = spec["assignment"]
            assignment = resolve_basin_assignment(
                basin_assignment,
                matrix,
                values,
                minimize=minimize,
                problem=problem,
                sample_source="the generated sample cloud",
            )
            radius = spec.get("radius")
            node_data, edge_counts = build_neighbor_lon_graph(
                matrix,
                assignment.basin_indices,
                values,
                assignment.representative_values,
                minimize=minimize,
                neighborhood_size=self.neighborhood_size,
                adjacency_radius=radius,
            )
            for node_id, data in node_data.items():
                data["solution"] = assignment.representative_matrix[
                    int(data["sample_index"])
                ]
            visualized_node_ids = select_visualized_nodes(
                node_data,
                edge_counts,
                max_nodes=self.max_visualized_nodes,
                minimize=minimize,
            )
            representative_projection = project_representatives(
                assignment.representative_matrix,
                basis,
                center,
            )
            suffix = spec["suffix"]
            graph_path = analysis_dir / (
                f"{Path(self.graph_filename).stem}_{suffix}"
                f"{Path(self.graph_filename).suffix}"
            )
            samples_path = analysis_dir / (
                f"{Path(self.samples_filename).stem}_{suffix}"
                f"{Path(self.samples_filename).suffix}"
            )
            write_lon_graph(
                graph_path,
                node_data,
                edge_counts,
                assignment.representative_matrix,
            )
            write_sampled_lon_points(
                samples_path,
                raw_matrix,
                sample_to_unique,
                matrix,
                values,
                assignment.basin_indices,
                assignment.representative_matrix,
            )
            adjacency_label = (
                f"radius {radius:g}" if radius is not None else "k-nearest adjacency"
            )
            if sample_source == "generated":
                source_description = (
                    "the analyzer generated the sample cloud using seed "
                    f"{self.sample_seed}"
                )
            else:
                source_description = (
                    f"the sample cloud contains only {sample_source}"
                )
            approximation_label = (
                "Objective-sampled" if sample_source == "generated"
                else "Experiment-sampled"
            )
            footer = (
                f"{approximation_label} approximation: "
                f"{source_description}.\n"
                f"Coverage: showing {len(visualized_node_ids)} of "
                f"{len(node_data)} inferred basins. Strategy: {spec['label']}.\n"
                "Position: basin representative in shared PCA coordinates. "
                "Color: representative objective value (yellow is better).\n"
                "Size: assigned unique samples, relative to the largest displayed "
                f"basin. Cross-basin edges use {adjacency_label} in solution space.\n"
                "Cross-basin neighbor incidences create arrows from worse to "
                "better; thickness and opacity encode incidence count."
            )
            panels.append(
                {
                    "radius": float(radius) if radius is not None else None,
                    "label": spec["label"],
                    "node_data": node_data,
                    "edge_counts": edge_counts,
                    "projection": representative_projection,
                    "visualized_node_ids": visualized_node_ids,
                    "title": (
                        f"{experiment_dir.name}: {approximation_label.lower()} "
                        f"approximate LON ({spec['label']})"
                    ),
                    "footer": footer,
                }
            )
            panel_metadata.append(
                {
                    "label": spec["label"],
                    "radius": float(radius) if radius is not None else None,
                    "basin_assignment": assignment.metadata,
                    "nodes": len(node_data),
                    "visualized_nodes": len(visualized_node_ids),
                    "edges": len(edge_counts),
                    "graph_output": str(graph_path.relative_to(experiment_dir)),
                    "samples_output": str(samples_path.relative_to(experiment_dir)),
                }
            )

        output_path = analysis_dir / self.output_filename
        html_path = analysis_dir / self.html_filename
        basin_count_path = analysis_dir / self.basin_count_filename
        save_lon_plot_stack(
            panels,
            projection,
            output_path,
            minimize=minimize,
            dpi=self.dpi,
        )
        save_basin_count_plot(
            [str(panel["label"]) for panel in panel_metadata],
            [int(panel["nodes"]) for panel in panel_metadata],
            basin_count_path,
            title=f"{experiment_dir.name}: inferred basins by assignment",
            dpi=self.dpi,
        )
        write_lon_radius_html(
            html_path,
            panels,
            minimize=minimize,
            experiment_name=experiment_dir.name,
            sample_count=int(raw_matrix.shape[0]),
            sample_seed=(
                self.sample_seed
                if sample_source == "generated" and sample_seed is None
                else sample_seed
            ),
            sample_source=sample_source,
            solution_dimension=width,
            max_visualized_nodes=self.max_visualized_nodes,
            basin_count_filename=self.basin_count_filename,
            view_label=(
                "objective-sampled LON"
                if sample_source == "generated"
                else "experiment-sampled LON"
            ),
            population_shape=problem_population_shape(problem),
        )
        write_metadata(
            metadata_path,
            {
                "status": "complete",
                "output": str(output_path.relative_to(experiment_dir)),
                "html_output": str(html_path.relative_to(experiment_dir)),
                "basin_count_output": str(
                    basin_count_path.relative_to(experiment_dir)
                ),
                "samples": int(raw_matrix.shape[0]),
                "unique_samples": int(matrix.shape[0]),
                "sample_source": sample_source,
                "sample_seed": (
                    self.sample_seed
                    if sample_source == "generated" and sample_seed is None
                    else sample_seed
                ),
                "runs": run_count,
                "adjacency_radii": radii,
                "basin_assignment_strategies": (
                    self.basin_assignment_strategies
                    if isinstance(self.basin_assignment_strategies, str)
                    else [
                        assignment.metadata(matrix)
                        for assignment in self.basin_assignment_strategies or []
                    ]
                ),
                "radius_panels": panel_metadata,
                "max_visualized_nodes": self.max_visualized_nodes,
                "optimization": "minimize" if minimize else "maximize",
                "original_dimension": int(width),
                "pca_center": center.tolist(),
                "pca_components": basis.tolist(),
                "explained_variance": variance.tolist(),
                "limitations": [
                    "Each radius is applied to both basin inference and edge adjacency.",
                    "All panels use the same samples and PCA projection.",
                    (
                        "The analyzer generated no samples; coverage is limited to "
                        "solutions recorded by completed experiment runs."
                        if sample_source != "generated"
                        else "The analyzer generated a deterministic sample cloud."
                    ),
                ],
            },
        )

    def resolved_basin_assignment(self) -> BasinAssignment:
        if self.basin_assignment is not None:
            return self.basin_assignment
        return KNearestBestWalkBasinAssignment(
            neighborhood_size=self.neighborhood_size
        )

    def resolved_assignment_strategy_specs(
        self,
        matrix: np.ndarray,
    ) -> list[dict[str, Any]]:
        return resolved_assignment_strategy_specs(
            matrix=matrix,
            basin_assignment_strategies=self.basin_assignment_strategies,
            neighborhood_size=self.neighborhood_size,
            adjacency_radius=self.adjacency_radius,
            sgd_endpoint_epsilons=self.sgd_endpoint_epsilons,
        )

    def resolved_radii(self, matrix: np.ndarray) -> list[float]:
        return resolved_radii(
            matrix,
            self.adjacency_radius,
            self.neighborhood_size,
        )

    def resolved_sgd_endpoint_epsilons(self) -> list[float]:
        return resolved_sgd_endpoint_epsilons(self.sgd_endpoint_epsilons)

    def skipped(self, reason: str) -> JsonDict:
        return {
            "status": "skipped",
            "reason": reason,
            "limitations": [
                (
                    "This analyzer requires an evaluable experiment problem "
                    "with sample_solution()."
                )
            ],
        }


@dataclass
class ExperimentSampledApproximateLONAnalyzer(
    ObjectiveSampledApproximateLONAnalyzer
):
    """Build a radius-series LON from samples recorded by completed runs."""

    name: str = "experiment_sampled_approximate_lon"
    level: AnalyzerLevel = "experiment"
    output_filename: str = "experiment_sampled_approximate_lon.png"
    basin_count_filename: str = (
        "experiment_sampled_approximate_lon_basin_counts.png"
    )
    html_filename: str = "experiment_sampled_approximate_lon_interactive.html"
    graph_filename: str = "experiment_sampled_approximate_lon_graph.json"
    samples_filename: str = "experiment_sampled_approximate_lon_samples.jsonl"
    overlap_html_filename: str = (
        "objective_sampled_approximate_lon_experiment_overlap_interactive.html"
    )
    overlap_tolerance: float | list[float] | None = None

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        raise NotImplementedError(
            "ExperimentSampledApproximateLONAnalyzer is experiment-level."
        )

    def analyze_setup(self, experiment: Experiment, experiment_dir: Path) -> None:
        raise NotImplementedError(
            "ExperimentSampledApproximateLONAnalyzer is experiment-level."
        )

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        analysis_dir = experiment_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = analysis_dir / f"{self.name}.json"

        problem = getattr(experiment, "problem", None)
        if problem is None or not hasattr(problem, "evaluate"):
            write_metadata(
                metadata_path,
                self.skipped("Experiment does not expose an evaluable problem."),
            )
            return
        if not isinstance(self.adjacency_radius, (list, tuple)):
            write_metadata(
                metadata_path,
                self.skipped("adjacency_radius must be a non-empty radius list."),
            )
            return

        run_data, samples = collect_run_samples(experiment_dir)
        if not samples:
            write_metadata(
                metadata_path,
                self.skipped(
                    "No completed runs with numeric current_solutions found."
                ),
            )
            return

        width = max(sample.shape[0] for sample in samples)
        raw_matrix = np.vstack([pad_sample(sample, width) for sample in samples])
        matrix, sample_to_unique = unique_sample_matrix(raw_matrix)
        values = evaluate_recorded_samples(problem, matrix)
        self.analyze_radius_series(
            problem,
            experiment_dir,
            analysis_dir,
            metadata_path,
            raw_matrix,
            sample_to_unique,
            matrix,
            values,
            bool(getattr(problem, "minimize", True)),
            width,
            sample_source="samples recorded by completed runs",
            sample_seed=None,
            run_count=len(run_data),
        )
        self.write_objective_overlap_html(
            experiment_dir,
            analysis_dir,
            minimize=bool(getattr(problem, "minimize", True)),
            problem=problem,
        )

    def write_objective_overlap_html(
        self,
        experiment_dir: Path,
        analysis_dir: Path,
        minimize: bool,
        problem: Any,
    ) -> None:
        radii = [float(radius) for radius in self.adjacency_radius or []]
        tolerances = self.resolved_overlap_tolerances(radii)
        objective_panels = []
        overlap_metadata = []
        for radius, tolerance in zip(radii, tolerances):
            objective_panel = load_lon_radius_panel(
                analysis_dir,
                self.objective_graph_filename,
                radius,
                max_visualized_nodes=self.max_visualized_nodes,
                minimize=minimize,
            )
            experiment_panel = load_lon_radius_panel(
                analysis_dir,
                self.graph_filename,
                radius,
                max_visualized_nodes=self.max_visualized_nodes,
                minimize=minimize,
            )
            node_mapping, node_distances = nearest_lon_node_matches(
                objective_panel,
                experiment_panel,
            )
            experiment_edges = set(experiment_panel["edge_counts"])
            candidate_edges = {
                (source, target): max(
                    node_distances[source], node_distances[target]
                )
                for source, target in objective_panel["edge_counts"]
                if (node_mapping[source], node_mapping[target]) in experiment_edges
            }
            matching_node_ids = {
                node_id
                for node_id, distance in node_distances.items()
                if distance <= tolerance
            }
            matching_edges = {
                edge for edge, distance in candidate_edges.items()
                if distance <= tolerance
            }
            objective_panel["overlap_node_distances"] = node_distances
            objective_panel["overlap_edge_distances"] = candidate_edges
            objective_panel["overlap_tolerance"] = tolerance
            objective_panel["overlap_max_tolerance"] = max(
                [tolerance, *node_distances.values()]
            )
            objective_panels.append(objective_panel)
            overlap_metadata.append(
                {
                    "radius": radius,
                    "tolerance": tolerance,
                    "matching_nodes": len(matching_node_ids),
                    "matching_edges": len(matching_edges),
                }
            )

        html_path = analysis_dir / self.overlap_html_filename
        objective_metadata_path = (
            analysis_dir / "objective_sampled_approximate_lon.json"
        )
        objective_metadata = json.loads(objective_metadata_path.read_text())
        write_lon_radius_html(
            html_path,
            objective_panels,
            minimize=minimize,
            experiment_name=experiment_dir.name,
            sample_count=int(objective_metadata["samples"]),
            sample_seed=objective_metadata.get("sample_seed"),
            solution_dimension=int(objective_metadata["original_dimension"]),
            max_visualized_nodes=self.max_visualized_nodes,
            basin_count_filename=(
                "objective_sampled_approximate_lon_basin_counts.png"
            ),
            sample_source="generated",
            view_label="objective-sampled LON with experiment overlap",
            overlap_label="Experiment-sampled overlap",
            population_shape=problem_population_shape(problem),
        )

        metadata_path = analysis_dir / f"{self.name}.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["objective_overlap_html_output"] = str(
            html_path.relative_to(experiment_dir)
        )
        metadata["objective_overlap_matching"] = overlap_metadata
        metadata["objective_overlap_definition"] = (
            "An objective-sampled representative matches its nearest "
            "experiment-sampled representative when their Euclidean distance "
            "does not exceed the configured tolerance. A directed edge matches "
            "when both mapped endpoints form a directed experiment-sampled edge."
        )
        write_metadata(metadata_path, metadata)

    @property
    def objective_graph_filename(self) -> str:
        return "objective_sampled_approximate_lon_graph.json"

    def resolved_overlap_tolerances(self, radii: list[float]) -> list[float]:
        if self.overlap_tolerance is None:
            return radii
        if isinstance(self.overlap_tolerance, (list, tuple)):
            tolerances = [float(value) for value in self.overlap_tolerance]
            if len(tolerances) != len(radii):
                raise ValueError(
                    "overlap_tolerance list must match adjacency_radius length."
                )
        else:
            tolerances = [float(self.overlap_tolerance) for _ in radii]
        if any(value < 0 for value in tolerances):
            raise ValueError("overlap tolerances must be non-negative.")
        return tolerances

    def skipped(self, reason: str) -> JsonDict:
        return {
            "status": "skipped",
            "reason": reason,
            "limitations": [
                (
                    "This analyzer requires completed runs with numeric vector "
                    "current_solutions and an evaluable experiment problem."
                )
            ],
        }


@dataclass
class MultiObjectiveSampledApproximateLONAnalyzer(Analyzer):
    """Approximate multi-objective LON using configurable neighborhood walks."""

    name: str = "multi_objective_sampled_approximate_lon"
    level: AnalyzerLevel = "setup"
    output_filename: str = "multi_objective_sampled_approximate_lon.png"
    basin_count_filename: str = (
        "multi_objective_sampled_approximate_lon_basin_counts.png"
    )
    html_filename: str = "multi_objective_sampled_approximate_lon_interactive.html"
    graph_filename: str = "multi_objective_sampled_approximate_lon_graph.json"
    sample_count: int = 2000
    sample_seed: int = 97531
    radius: float | list[float] = 1.0
    neighbor_comparison: MultiObjectiveNeighborComparison | None = None
    max_visualized_nodes: int = 150
    dpi: int = 140

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        raise NotImplementedError(
            "MultiObjectiveSampledApproximateLONAnalyzer is setup-level."
        )

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        raise NotImplementedError(
            "MultiObjectiveSampledApproximateLONAnalyzer is setup-level."
        )

    def analyze_setup(self, experiment: Experiment, experiment_dir: Path) -> None:
        from .multiobjective import objective_directions, pareto_onion_layers

        problem = getattr(experiment, "problem", None)
        objective_count = int(getattr(problem, "objective_count", 1))
        if problem is None or objective_count < 2:
            raise ValueError("A problem with at least two objectives is required.")
        if not hasattr(problem, "sample_solution") or not hasattr(problem, "evaluate"):
            raise ValueError("Problem must expose sample_solution() and evaluate().")
        radii = (
            [float(value) for value in self.radius]
            if isinstance(self.radius, (list, tuple))
            else [float(self.radius)]
        )
        if not radii or any(value < 0 for value in radii):
            raise ValueError("radius values must be a non-empty non-negative list.")
        if self.sample_count <= 0:
            raise ValueError("sample_count must be positive.")

        analysis_dir = experiment_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(self.sample_seed)
        samples = [
            np.asarray(problem.sample_solution(rng), dtype=float).reshape(-1)
            for _ in range(self.sample_count)
        ]
        width = max(len(sample) for sample in samples)
        raw_matrix = np.vstack([pad_sample(sample, width) for sample in samples])
        matrix, _ = unique_sample_matrix(raw_matrix)
        objective_values = np.vstack(
            [np.asarray(problem.evaluate(sample), dtype=float) for sample in matrix]
        )
        if objective_values.shape[1] != objective_count:
            raise ValueError("Problem objective vectors do not match objective_count.")
        objectives_minimize = objective_directions(problem, objective_count)
        pareto_layers = pareto_onion_layers(objective_values, objectives_minimize)
        comparison = self.neighbor_comparison or ParetoDominanceNeighborComparison()
        projection, basis, center, variance = project_with_pca(matrix)

        panels = []
        radius_metadata = []
        for radius in radii:
            basin_indices = assign_multiobjective_radius_basins(
                matrix,
                objective_values,
                objectives_minimize,
                pareto_layers,
                radius,
                comparison,
            )
            node_data, edge_counts = build_multiobjective_neighbor_lon_graph(
                matrix,
                basin_indices,
                pareto_layers,
                radius,
            )
            for node_id in node_data:
                node_data[node_id]["objectives"] = objective_values[node_id]
                node_data[node_id]["solution"] = matrix[node_id]
            visualized = select_visualized_nodes(
                node_data,
                edge_counts,
                self.max_visualized_nodes,
                minimize=True,
            )
            suffix = radius_filename_suffix(radius)
            graph_path = analysis_dir / (
                f"{Path(self.graph_filename).stem}_radius_{suffix}.json"
            )
            write_multiobjective_lon_graph(
                graph_path,
                node_data,
                edge_counts,
                matrix,
                objective_values,
                pareto_layers,
            )
            panels.append(
                {
                    "radius": radius,
                    "node_data": node_data,
                    "edge_counts": edge_counts,
                    "visualized_node_ids": visualized,
                    "title": (
                        f"{experiment_dir.name}: multi-objective approximate LON "
                        f"(radius={radius:g})"
                    ),
                    "footer": (
                        f"Pareto-dominance walks; radius={radius:g}. Color is "
                        "global Pareto layer (0 is best). Node size is assigned "
                        "samples. Edges aggregate cross-basin radius adjacency."
                    ),
                    "colorbar_label": "Pareto layer",
                }
            )
            radius_metadata.append(
                {
                    "radius": radius,
                    "nodes": len(node_data),
                    "edges": len(edge_counts),
                    "visualized_nodes": len(visualized),
                    "graph_output": str(graph_path.relative_to(experiment_dir)),
                }
            )

        output_path = analysis_dir / self.output_filename
        html_path = analysis_dir / self.html_filename
        basin_count_path = analysis_dir / self.basin_count_filename
        save_lon_plot_stack(panels, projection, output_path, minimize=True, dpi=self.dpi)
        if len(radii) > 1:
            save_radius_basin_count_plot(
                radii,
                [int(panel["nodes"]) for panel in radius_metadata],
                basin_count_path,
                title=f"{experiment_dir.name}: inferred basins by radius",
                dpi=self.dpi,
            )
        write_lon_radius_html(
            html_path,
            panels,
            minimize=True,
            experiment_name=experiment_dir.name,
            sample_count=int(raw_matrix.shape[0]),
            sample_seed=self.sample_seed,
            solution_dimension=width,
            max_visualized_nodes=self.max_visualized_nodes,
            basin_count_filename=self.basin_count_filename,
            view_label="multi-objective sampled LON",
            color_label="Pareto layer",
            optimization_label="multi-objective",
            adjacency_description=(
                "For every unique sampled solution, Euclidean distance is measured "
                "in decision space. Samples within the current radius are neighbors; "
                "different basin assignments create cross-basin incidences."
            ),
            arrow_description=(
                "Incidences are aggregated by basin pair. Arrows point from the "
                "higher Pareto-layer representative to the lower-layer one; equal "
                "layers use a stable sample-ID direction. Width and opacity encode "
                "ordered incidence count."
            ),
            population_shape=problem_population_shape(problem),
        )
        write_metadata(
            analysis_dir / f"{self.name}.json",
            {
                "status": "complete",
                "output": str(output_path.relative_to(experiment_dir)),
                "html_output": str(html_path.relative_to(experiment_dir)),
                "basin_count_output": (
                    str(basin_count_path.relative_to(experiment_dir))
                    if len(radii) > 1
                    else None
                ),
                "samples": int(raw_matrix.shape[0]),
                "unique_samples": int(matrix.shape[0]),
                "sample_seed": self.sample_seed,
                "objective_count": objective_count,
                "objectives_minimize": objectives_minimize,
                "neighbor_comparison": comparison.metadata(),
                "radius_panels": radius_metadata,
                "pca_center": center.tolist(),
                "pca_components": basis.tolist(),
                "explained_variance": variance.tolist(),
                "limitations": [
                    "Only strictly dominating moves are allowed; incomparable neighbors do not advance a walk.",
                    "Global Pareto layer is computed over the deterministic sampled cloud.",
                    "Equal-layer cross-basin edges use a stable sample-index direction.",
                ],
            },
        )


def collect_run_samples(
    experiment_dir: Path,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    run_data = []
    all_samples = []
    sample_offset = 0
    for run_dir in completed_run_dirs(experiment_dir):
        frames = samples_by_step(load_trace_steps(run_dir / "trace.jsonl"))
        frame_indices = []
        for frame in frames:
            indices = list(range(sample_offset, sample_offset + len(frame)))
            frame_indices.append(indices)
            sample_offset += len(frame)
            all_samples.extend(frame)
        if any(frame_indices):
            run_data.append(
                {
                    "run_dir": run_dir,
                    "frames": frames,
                    "frame_indices": frame_indices,
                }
            )
    return run_data, all_samples


def evaluate_recorded_samples(problem: Any, matrix: np.ndarray) -> np.ndarray:
    return np.array([float(problem.evaluate(sample)) for sample in matrix], dtype=float)


def unique_sample_matrix(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    index_by_row: dict[tuple[float, ...], int] = {}
    sample_to_unique = np.empty(len(matrix), dtype=int)

    for sample_index, sample in enumerate(matrix):
        key = tuple(float(value) for value in sample)
        unique_index = index_by_row.get(key)
        if unique_index is None:
            unique_index = len(rows)
            index_by_row[key] = unique_index
            rows.append(sample)
        sample_to_unique[sample_index] = unique_index

    return np.vstack(rows), sample_to_unique


def resolve_basin_assignment(
    basin_assignment: BasinAssignment,
    matrix: np.ndarray,
    values: np.ndarray,
    minimize: bool,
    problem: Any,
    sample_source: str,
) -> BasinAssignmentResult:
    raw_result = basin_assignment.assign(
        matrix,
        values,
        minimize=minimize,
        problem=problem,
    )
    if isinstance(raw_result, BasinAssignmentResult):
        return raw_result
    return BasinAssignmentResult(
        basin_indices=np.asarray(raw_result, dtype=int),
        representative_matrix=matrix,
        representative_values=values,
        metadata=basin_assignment.metadata(matrix),
        limitation=basin_assignment.limitation(sample_source),
    )


def assignment_strategy_spec(assignment: BasinAssignment) -> dict[str, Any]:
    if isinstance(assignment, KNearestBestWalkBasinAssignment):
        return {
            "assignment": assignment,
            "radius": None,
            "label": f"k-nearest best walk (k={assignment.neighborhood_size})",
            "suffix": f"knn_{assignment.neighborhood_size}",
        }
    if isinstance(assignment, RadiusBestWalkBasinAssignment):
        return {
            "assignment": assignment,
            "radius": float(assignment.radius),
            "label": f"radius best walk (r={assignment.radius:g})",
            "suffix": f"radius_{radius_filename_suffix(assignment.radius)}",
        }
    if isinstance(assignment, SGDFiniteDifferenceBasinAssignment):
        return {
            "assignment": assignment,
            "radius": None,
            "label": (
                "finite-difference SGD endpoints "
                f"(epsilon={assignment.endpoint_epsilon:g})"
            ),
            "suffix": (
                "sgd_endpoints_epsilon_"
                f"{radius_filename_suffix(assignment.endpoint_epsilon)}"
            ),
        }
    metadata = assignment.metadata(np.empty((0, 0)))
    label = str(metadata.get("type", type(assignment).__name__))
    return {
        "assignment": assignment,
        "radius": None,
        "label": label,
        "suffix": safe_filename_suffix(label),
    }


def resolved_assignment_strategy_specs(
    matrix: np.ndarray,
    basin_assignment_strategies: list[BasinAssignment] | str | None,
    neighborhood_size: int,
    adjacency_radius: float | list[float] | None,
    sgd_endpoint_epsilons: list[float] | tuple[float, ...],
) -> list[dict[str, Any]]:
    if basin_assignment_strategies == "all":
        strategies: list[BasinAssignment] = [
            KNearestBestWalkBasinAssignment(neighborhood_size=neighborhood_size),
            *[
                RadiusBestWalkBasinAssignment(radius=radius)
                for radius in resolved_radii(
                    matrix,
                    adjacency_radius,
                    neighborhood_size,
                )
            ],
            *[
                SGDFiniteDifferenceBasinAssignment(endpoint_epsilon=epsilon)
                for epsilon in resolved_sgd_endpoint_epsilons(
                    sgd_endpoint_epsilons
                )
            ],
        ]
    elif basin_assignment_strategies is None:
        strategies = [
            RadiusBestWalkBasinAssignment(radius=radius)
            for radius in resolved_radii(
                matrix,
                adjacency_radius,
                neighborhood_size,
            )
        ]
    elif isinstance(basin_assignment_strategies, str):
        raise ValueError(
            "basin_assignment_strategies must be a list, None, or 'all'."
        )
    else:
        strategies = list(basin_assignment_strategies)
        if not strategies:
            raise ValueError("basin_assignment_strategies must not be empty.")

    return [assignment_strategy_spec(strategy) for strategy in strategies]


def resolved_radii(
    matrix: np.ndarray,
    adjacency_radius: float | list[float] | None,
    neighborhood_size: int,
) -> list[float]:
    if isinstance(adjacency_radius, (list, tuple)):
        radii = [float(radius) for radius in adjacency_radius]
    elif adjacency_radius is not None:
        radii = [float(adjacency_radius)]
    else:
        radii = [default_assignment_radius(matrix, neighborhood_size)]
    if not radii:
        raise ValueError("adjacency_radius list must not be empty.")
    if any(radius < 0.0 for radius in radii):
        raise ValueError("adjacency radii must be non-negative.")
    return radii


def resolved_sgd_endpoint_epsilons(
    sgd_endpoint_epsilons: list[float] | tuple[float, ...],
) -> list[float]:
    epsilons = [float(epsilon) for epsilon in sgd_endpoint_epsilons]
    if not epsilons:
        raise ValueError("sgd_endpoint_epsilons must not be empty.")
    if any(epsilon < 0.0 for epsilon in epsilons):
        raise ValueError("sgd_endpoint_epsilons must be non-negative.")
    return epsilons


def default_assignment_radius(matrix: np.ndarray, neighborhood_size: int) -> float:
    if len(matrix) <= 1:
        return 0.0
    neighbor_count = max(1, min(neighborhood_size, len(matrix) - 1))
    kth_distances = []
    for index, sample in enumerate(matrix):
        distances = np.linalg.norm(matrix - sample, axis=1)
        distances[index] = np.inf
        nearest = np.partition(distances, neighbor_count - 1)[neighbor_count - 1]
        kth_distances.append(float(nearest))
    return float(np.median(kth_distances))


def cluster_endpoints(
    endpoints: np.ndarray,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    basin_indices = np.empty(len(endpoints), dtype=int)
    representatives: list[np.ndarray] = []
    for index, endpoint in enumerate(endpoints):
        basin = None
        for representative_index, representative in enumerate(representatives):
            if np.linalg.norm(endpoint - representative) <= epsilon:
                basin = representative_index
                break
        if basin is None:
            basin = len(representatives)
            representatives.append(endpoint.copy())
        basin_indices[index] = basin
    if not representatives:
        return basin_indices, np.empty((0, endpoints.shape[1]), dtype=float)
    return basin_indices, np.vstack(representatives)


def bounds_for_problem(problem: Any, dimension: int) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray(getattr(problem, "lower_bound", -np.inf), dtype=float)
    upper = np.asarray(getattr(problem, "upper_bound", np.inf), dtype=float)
    if lower.shape == ():
        lower = np.full(dimension, float(lower))
    if upper.shape == ():
        upper = np.full(dimension, float(upper))
    lower = lower.reshape(-1)
    upper = upper.reshape(-1)
    if lower.size != dimension or upper.size != dimension:
        raise ValueError("Problem bounds must match sampled solution dimension.")
    return lower, upper


def project_representatives(
    representative_matrix: np.ndarray,
    basis: np.ndarray,
    center: np.ndarray,
) -> np.ndarray:
    width = center.shape[0]
    padded = np.vstack(
        [pad_sample(np.asarray(sample, dtype=float).reshape(-1), width) for sample in representative_matrix]
    )
    return project_centered(padded - center, basis)


def approximate_sample_basins(
    matrix: np.ndarray,
    values: np.ndarray,
    minimize: bool,
    neighborhood_size: int,
) -> np.ndarray:
    return KNearestBestWalkBasinAssignment(neighborhood_size).assign(
        matrix,
        values,
        minimize,
    )


def follow_best_neighbor(index: int, best_neighbors: np.ndarray) -> int:
    seen = set()
    current = int(index)
    while current not in seen:
        seen.add(current)
        next_index = int(best_neighbors[current])
        if next_index == current:
            return current
        current = next_index
    return min(seen)


def assign_multiobjective_radius_basins(
    matrix: np.ndarray,
    objective_values: np.ndarray,
    objectives_minimize: list[bool],
    pareto_layers: np.ndarray,
    radius: float,
    comparison: MultiObjectiveNeighborComparison,
) -> np.ndarray:
    next_indices = np.empty(len(matrix), dtype=int)
    for index, sample in enumerate(matrix):
        distances = np.linalg.norm(matrix - sample, axis=1)
        nearby = np.flatnonzero(distances <= radius)
        next_indices[index] = comparison.choose(
            index,
            nearby,
            objective_values,
            objectives_minimize,
            pareto_layers,
        )
    return np.array(
        [follow_best_neighbor(index, next_indices) for index in range(len(matrix))],
        dtype=int,
    )


def build_multiobjective_neighbor_lon_graph(
    matrix: np.ndarray,
    basin_indices: np.ndarray,
    pareto_layers: np.ndarray,
    radius: float,
) -> tuple[dict[int, dict[str, Any]], dict[tuple[int, int], int]]:
    node_data: dict[int, dict[str, Any]] = {}
    edge_counts: dict[tuple[int, int], int] = {}
    for basin_index in basin_indices:
        basin = int(basin_index)
        data = node_data.setdefault(
            basin,
            {
                "sample_index": basin,
                "value": float(pareto_layers[basin]),
                "assigned_samples": 0,
                "visits": 0,
            },
        )
        data["assigned_samples"] += 1
    for index, sample in enumerate(matrix):
        distances = np.linalg.norm(matrix - sample, axis=1)
        distances[index] = np.inf
        for neighbor in np.flatnonzero(distances <= radius):
            first = int(basin_indices[index])
            second = int(basin_indices[int(neighbor)])
            if first == second:
                continue
            first_layer = int(pareto_layers[first])
            second_layer = int(pareto_layers[second])
            if first_layer > second_layer:
                edge = (first, second)
            elif second_layer > first_layer:
                edge = (second, first)
            else:
                edge = (max(first, second), min(first, second))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    return node_data, edge_counts


def best_index(indices: np.ndarray, values: np.ndarray, minimize: bool) -> int:
    candidate_values = values[indices]
    selected = int(
        np.argmin(candidate_values) if minimize else np.argmax(candidate_values)
    )
    return int(indices[selected])


def build_lon_graph(
    run_data: list[dict[str, Any]],
    sample_to_unique: np.ndarray,
    basin_indices: np.ndarray,
    sample_values: np.ndarray,
    representative_values: np.ndarray,
    minimize: bool,
) -> tuple[dict[int, dict[str, Any]], dict[tuple[int, int], int]]:
    node_data: dict[int, dict[str, Any]] = {}
    edge_counts: dict[tuple[int, int], int] = {}

    for sample_index, basin_index in enumerate(basin_indices):
        data = node_data.setdefault(
            int(basin_index),
            {
                "sample_index": int(basin_index),
                "value": float(representative_values[basin_index]),
                "assigned_samples": 0,
                "visits": 0,
            },
        )
        data["assigned_samples"] += 1

    for item in run_data:
        previous_basin = None
        for frame_indices in item["frame_indices"]:
            if not frame_indices:
                continue
            frame_array = sample_to_unique[np.array(frame_indices, dtype=int)]
            representative = best_index(frame_array, sample_values, minimize)
            basin = int(basin_indices[representative])
            node_data[basin]["visits"] += 1
            if previous_basin is not None and previous_basin != basin:
                edge = (previous_basin, basin)
                edge_counts[edge] = edge_counts.get(edge, 0) + 1
            previous_basin = basin

    return node_data, edge_counts


def build_neighbor_lon_graph(
    matrix: np.ndarray,
    basin_indices: np.ndarray,
    sample_values: np.ndarray,
    representative_values: np.ndarray,
    minimize: bool,
    neighborhood_size: int,
    adjacency_radius: float | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[tuple[int, int], int]]:
    node_data: dict[int, dict[str, Any]] = {}
    edge_counts: dict[tuple[int, int], int] = {}
    if adjacency_radius is not None and adjacency_radius < 0:
        raise ValueError("adjacency_radius must be non-negative.")
    neighbor_count = max(1, min(neighborhood_size, len(matrix) - 1))

    for sample_index, basin_index in enumerate(basin_indices):
        data = node_data.setdefault(
            int(basin_index),
            {
                "sample_index": int(basin_index),
                "value": float(representative_values[basin_index]),
                "assigned_samples": 0,
                "visits": 0,
            },
        )
        data["assigned_samples"] += 1

    for index, sample in enumerate(matrix):
        distances = np.linalg.norm(matrix - sample, axis=1)
        distances[index] = np.inf
        if adjacency_radius is None:
            nearest = np.argpartition(distances, neighbor_count - 1)[:neighbor_count]
        else:
            nearest = np.flatnonzero(distances <= adjacency_radius)
        source = int(basin_indices[index])
        for neighbor in nearest:
            target = int(basin_indices[int(neighbor)])
            if source == target:
                continue
            edge = directed_basin_edge(source, target, representative_values, minimize)
            edge_counts[edge] = edge_counts.get(edge, 0) + 1

    return node_data, edge_counts


def directed_basin_edge(
    first: int,
    second: int,
    values: np.ndarray,
    minimize: bool,
) -> tuple[int, int]:
    if minimize:
        return (first, second) if values[first] >= values[second] else (second, first)
    return (first, second) if values[first] <= values[second] else (second, first)


def write_sampled_lon_points(
    path: Path,
    raw_matrix: np.ndarray,
    sample_to_unique: np.ndarray,
    matrix: np.ndarray,
    values: np.ndarray,
    basin_indices: np.ndarray,
    representative_matrix: np.ndarray,
) -> None:
    with path.open("w") as handle:
        for index, sample in enumerate(raw_matrix):
            unique_index = int(sample_to_unique[index])
            payload = {
                "sample_index": index,
                "solution": sample.tolist(),
                "unique_sample_index": unique_index,
                "objective_value": float(values[unique_index]),
                "basin_sample_index": int(basin_indices[unique_index]),
                "basin_solution": representative_matrix[
                    int(basin_indices[unique_index])
                ].tolist(),
            }
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def write_lon_graph(
    path: Path,
    node_data: dict[int, dict[str, Any]],
    edge_counts: dict[tuple[int, int], int],
    matrix: np.ndarray,
) -> None:
    nodes = []
    for node_id in sorted(node_data):
        data = node_data[node_id]
        sample_index = int(data["sample_index"])
        nodes.append(
            {
                "id": int(node_id),
                "sample_index": sample_index,
                "solution": matrix[sample_index].tolist(),
                "objective_value": float(data["value"]),
                "assigned_samples": int(data["assigned_samples"]),
                "visits": int(data["visits"]),
            }
        )

    edges = [
        {
            "source": int(source),
            "target": int(target),
            "weight": int(weight),
        }
        for (source, target), weight in sorted(edge_counts.items())
    ]
    write_metadata(
        path,
        {
            "nodes": nodes,
            "edges": edges,
        },
    )


def write_multiobjective_lon_graph(
    path: Path,
    node_data: dict[int, dict[str, Any]],
    edge_counts: dict[tuple[int, int], int],
    matrix: np.ndarray,
    objective_values: np.ndarray,
    pareto_layers: np.ndarray,
) -> None:
    write_metadata(
        path,
        {
            "nodes": [
                {
                    "id": int(node_id),
                    "sample_index": int(node_id),
                    "solution": matrix[node_id].tolist(),
                    "objectives": objective_values[node_id].tolist(),
                    "pareto_layer": int(pareto_layers[node_id]),
                    "assigned_samples": int(
                        node_data[node_id]["assigned_samples"]
                    ),
                }
                for node_id in sorted(node_data)
            ],
            "edges": [
                {
                    "source": int(source),
                    "target": int(target),
                    "weight": int(weight),
                    "direction": "higher_pareto_layer_to_lower",
                }
                for (source, target), weight in sorted(edge_counts.items())
            ],
        },
    )


def save_lon_plot(
    node_data: dict[int, dict[str, Any]],
    edge_counts: dict[tuple[int, int], int],
    projection: np.ndarray,
    output_path: Path,
    title: str,
    minimize: bool,
    visualized_node_ids: list[int],
    footer: str,
    dpi: int,
    footer_below_plot: bool = False,
    colorbar_label: str = "Objective value",
) -> None:
    node_ids = sorted(visualized_node_ids)
    visible = set(node_ids)
    positions = {node_id: projection[node_id] for node_id in node_ids}
    assigned = np.array(
        [node_data[node_id]["assigned_samples"] for node_id in node_ids]
    )
    values = np.array([node_data[node_id]["value"] for node_id in node_ids])
    sizes = 80.0 + 280.0 * np.sqrt(assigned / max(float(np.max(assigned)), 1.0))

    fig, ax = plt.subplots(figsize=(8, 7 if footer_below_plot else 6))
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, alpha=0.25)

    visible_edges = {
        edge: count
        for edge, count in edge_counts.items()
        if edge[0] in visible and edge[1] in visible
    }
    if visible_edges:
        max_edge = max(visible_edges.values())
        for (source, target), count in visible_edges.items():
            start = positions[source]
            end = positions[target]
            ax.annotate(
                "",
                xy=end,
                xytext=start,
                arrowprops={
                    "arrowstyle": "->",
                    "color": "0.35",
                    "alpha": 0.25 + 0.55 * (count / max_edge),
                    "linewidth": 0.7 + 2.5 * (count / max_edge),
                    "shrinkA": 10,
                    "shrinkB": 10,
                },
            )

    xy = np.vstack([positions[node_id] for node_id in node_ids])
    cmap = "viridis_r" if minimize else "viridis"
    scatter = ax.scatter(
        xy[:, 0],
        xy[:, 1],
        s=sizes,
        c=values,
        cmap=cmap,
        edgecolor="black",
        linewidth=0.6,
        alpha=0.9,
    )
    for node_id in node_ids:
        if node_data[node_id]["visits"] > 0:
            x, y = positions[node_id]
            ax.text(
                x,
                y,
                str(node_data[node_id]["visits"]),
                ha="center",
                va="center",
                fontsize=8,
                color="white",
            )
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label(colorbar_label)
    if footer_below_plot:
        fig.text(
            0.06,
            0.025,
            footer,
            fontsize=7.5,
            color="0.2",
            ha="left",
            va="bottom",
            linespacing=1.35,
            bbox={
                "boxstyle": "round,pad=0.6",
                "facecolor": "0.97",
                "edgecolor": "0.65",
                "linewidth": 0.8,
            },
        )
        fig.tight_layout(rect=(0.0, 0.25, 1.0, 1.0))
    else:
        ax.text(
            0.01,
            0.01,
            footer,
            transform=ax.transAxes,
            fontsize=8,
            color="0.25",
            ha="left",
            va="bottom",
        )
        fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def save_lon_plot_stack(
    panels: list[dict[str, Any]],
    projection: np.ndarray,
    output_path: Path,
    minimize: bool,
    dpi: int,
) -> None:
    """Render radius-specific LON plots into one top-to-bottom image."""
    with tempfile.TemporaryDirectory(prefix="alice-lon-") as temporary_dir:
        panel_images = []
        for index, panel in enumerate(panels):
            panel_path = Path(temporary_dir) / f"panel-{index}.png"
            save_lon_plot(
                panel["node_data"],
                panel["edge_counts"],
                panel.get("projection", projection),
                panel_path,
                title=panel["title"],
                minimize=minimize,
                visualized_node_ids=panel["visualized_node_ids"],
                footer=panel["footer"],
                dpi=dpi,
                footer_below_plot=True,
                colorbar_label=panel.get("colorbar_label", "Objective value"),
            )
            panel_images.append(plt.imread(panel_path))

        fig, axes = plt.subplots(
            len(panel_images),
            1,
            figsize=(8, 7 * len(panel_images)),
            squeeze=False,
        )
        for ax, panel_image in zip(axes[:, 0], panel_images):
            ax.imshow(panel_image)
            ax.axis("off")
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0, hspace=0)
        fig.savefig(output_path, dpi=dpi)
        plt.close(fig)


def save_radius_basin_count_plot(
    radii: list[float],
    basin_counts: list[int],
    output_path: Path,
    title: str,
    dpi: int,
) -> None:
    if len(radii) != len(basin_counts):
        raise ValueError("radii and basin_counts must have the same length.")
    if not radii:
        raise ValueError("At least one radius is required.")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(radii, basin_counts, marker="o", linewidth=1.8, color="tab:blue")
    ax.set_title(title)
    ax.set_xlabel("Radius")
    ax.set_ylabel("Number of inferred basins")
    ax.grid(True, alpha=0.3)
    ax.margins(y=0.12)
    ax.set_ylim(bottom=0)
    for radius, count in zip(radii, basin_counts):
        ax.annotate(
            str(count),
            (radius, count),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def save_basin_count_plot(
    labels: list[str],
    basin_counts: list[int],
    output_path: Path,
    title: str,
    dpi: int,
) -> None:
    if len(labels) != len(basin_counts):
        raise ValueError("labels and basin_counts must have the same length.")
    if not labels:
        raise ValueError("At least one assignment strategy is required.")

    x = np.arange(len(labels), dtype=int)
    fig, ax = plt.subplots(figsize=(max(7.5, 1.4 * len(labels)), 4.8))
    ax.plot(x, basin_counts, marker="o", linewidth=1.8, color="tab:blue")
    ax.set_title(title)
    ax.set_xlabel("Assignment strategy")
    ax.set_ylabel("Number of inferred basins")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(True, alpha=0.3, axis="y")
    ax.margins(y=0.12)
    ax.set_ylim(bottom=0)
    for index, count in zip(x, basin_counts):
        ax.annotate(
            str(count),
            (index, count),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def radius_filename_suffix(radius: float) -> str:
    return format(radius, "g").replace("-", "minus_").replace(".", "p")


def problem_population_shape(problem: Any) -> tuple[int, int] | None:
    population_size = getattr(problem, "population_size", None)
    candidate_dimension = getattr(problem, "candidate_dimension", None)
    if isinstance(population_size, int) and isinstance(candidate_dimension, int):
        return population_size, candidate_dimension
    return None


def classical_mds(matrix: np.ndarray, dimensions: int = 2) -> np.ndarray:
    """Return classical-MDS coordinates for Euclidean rows via centered SVD."""
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2:
        raise ValueError("MDS input must be a two-dimensional matrix.")
    sample_count = values.shape[0]
    coordinates = np.zeros((sample_count, dimensions), dtype=float)
    if sample_count <= 1:
        return coordinates
    centered = values - np.mean(values, axis=0)
    left_vectors, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    positive = np.flatnonzero(singular_values > 1e-12)
    for coordinate_index, singular_index in enumerate(positive[:dimensions]):
        axis = left_vectors[:, singular_index] * singular_values[singular_index]
        nonzero = np.flatnonzero(np.abs(axis) > 1e-12)
        if nonzero.size and axis[nonzero[0]] < 0:
            axis = -axis
        coordinates[:, coordinate_index] = axis
    return coordinates


def canonical_population_vector(
    solution: np.ndarray, population_shape: tuple[int, int]
) -> np.ndarray:
    population = np.asarray(solution, dtype=float).reshape(population_shape)
    order = np.lexsort(tuple(population[:, column] for column in reversed(range(population.shape[1]))))
    return population[order].reshape(-1)


def safe_filename_suffix(value: str) -> str:
    return "".join(
        character if character.isalnum() else "_" for character in value
    ).strip("_")


def load_lon_radius_panel(
    analysis_dir: Path,
    graph_filename: str,
    radius: float,
    max_visualized_nodes: int,
    minimize: bool,
) -> dict[str, Any]:
    graph_path = analysis_dir / (
        f"{Path(graph_filename).stem}_radius_{radius_filename_suffix(radius)}"
        f"{Path(graph_filename).suffix}"
    )
    if not graph_path.is_file():
        raise FileNotFoundError(
            f"Required radius graph does not exist: {graph_path}"
        )
    graph = json.loads(graph_path.read_text())
    node_data = {
        int(node["id"]): {
            "sample_index": int(node["sample_index"]),
            "value": float(node["objective_value"]),
            "assigned_samples": int(node["assigned_samples"]),
            "visits": int(node.get("visits", 0)),
            "solution": np.asarray(node["solution"], dtype=float),
        }
        for node in graph["nodes"]
    }
    edge_counts = {
        (int(edge["source"]), int(edge["target"])): int(edge["weight"])
        for edge in graph["edges"]
    }
    return {
        "radius": radius,
        "node_data": node_data,
        "edge_counts": edge_counts,
        "visualized_node_ids": select_visualized_nodes(
            node_data,
            edge_counts,
            max_nodes=max_visualized_nodes,
            minimize=minimize,
        ),
    }


def nearest_lon_node_matches(
    source_panel: dict[str, Any],
    target_panel: dict[str, Any],
) -> tuple[dict[int, int], dict[int, float]]:
    """Map every source node to its nearest target and record the distance."""
    target_ids = sorted(target_panel["node_data"])
    if not target_ids:
        return {}, {}
    target_matrix = np.vstack(
        [target_panel["node_data"][node_id]["solution"] for node_id in target_ids]
    )
    mapping = {}
    distances_by_source = {}
    for source_id in sorted(source_panel["node_data"]):
        solution = source_panel["node_data"][source_id]["solution"]
        distances = np.linalg.norm(target_matrix - solution, axis=1)
        nearest_offset = int(np.argmin(distances))
        mapping[source_id] = target_ids[nearest_offset]
        distances_by_source[source_id] = float(distances[nearest_offset])
    return mapping, distances_by_source


def write_lon_radius_html(
    path: Path,
    panels: list[dict[str, Any]],
    minimize: bool,
    experiment_name: str,
    sample_count: int,
    sample_seed: int | None,
    solution_dimension: int,
    max_visualized_nodes: int,
    basin_count_filename: str,
    sample_source: str = "generated",
    view_label: str = "objective-sampled LON",
    color_label: str = "Objective",
    optimization_label: str | None = None,
    adjacency_description: str | None = None,
    arrow_description: str | None = None,
    overlap_label: str | None = None,
    population_shape: tuple[int, int] | None = None,
) -> None:
    payload_panels = []
    for panel in panels:
        visible = set(panel["visualized_node_ids"])
        edge_nodes = {
            node_id for edge in panel["edge_counts"] for node_id in edge
        }

        def node_rank(node_id: int) -> tuple[float, float, float, float]:
            data = panel["node_data"][node_id]
            value_score = -data["value"] if minimize else data["value"]
            return (
                float(data["visits"]),
                float(node_id in edge_nodes),
                float(data["assigned_samples"]),
                float(value_score),
            )

        ranked_node_ids = sorted(
            panel["node_data"],
            key=node_rank,
            reverse=True,
        )
        solutions = np.vstack(
            [panel["node_data"][node_id]["solution"] for node_id in ranked_node_ids]
        )
        if population_shape is None:
            search_vectors = solutions
            population_coordinates = None
        else:
            populations = [solution.reshape(population_shape) for solution in solutions]
            search_vectors = np.vstack(
                [population.mean(axis=0) for population in populations]
            )
            population_vectors = np.vstack(
                [
                    canonical_population_vector(solution, population_shape)
                    for solution in solutions
                ]
            )
            population_coordinates = classical_mds(population_vectors)
        search_coordinates = classical_mds(search_vectors)
        objective_vectors = [
            panel["node_data"][node_id].get("objectives")
            for node_id in ranked_node_ids
        ]
        has_multiobjective_fitness = all(
            vector is not None and np.asarray(vector).size > 1
            for vector in objective_vectors
        )
        if has_multiobjective_fitness:
            fitness_coordinates = classical_mds(
                np.vstack([np.asarray(vector, dtype=float) for vector in objective_vectors])
            )
        else:
            fitness_coordinates = np.column_stack(
                (
                    [panel["node_data"][node_id]["value"] for node_id in ranked_node_ids],
                    np.zeros(len(ranked_node_ids)),
                )
            )
        all_nodes = [
            {
                "id": int(node_id),
                "objective": float(panel["node_data"][node_id]["value"]),
                "assignedSamples": int(
                    panel["node_data"][node_id]["assigned_samples"]
                ),
                "positions": {
                    "fitness": fitness_coordinates[index].tolist(),
                    "search": search_coordinates[index].tolist(),
                    "population": (
                        population_coordinates[index].tolist()
                        if population_coordinates is not None
                        else None
                    ),
                },
            }
            for index, node_id in enumerate(ranked_node_ids)
        ]
        all_weighted_links = [
            {
                "source": int(source),
                "target": int(target),
                "weight": int(weight),
            }
            for (source, target), weight in sorted(panel["edge_counts"].items())
        ]
        nodes = [node for node in all_nodes if node["id"] in visible]
        links = [
            link
            for link in all_weighted_links
            if link["source"] in visible and link["target"] in visible
        ]
        payload_panels.append(
            {
                "radius": (
                    float(panel["radius"]) if panel.get("radius") is not None else None
                ),
                "label": str(panel.get("label", f"radius = {panel['radius']}")),
                "nodes": nodes,
                "links": links,
                "allNodes": all_nodes,
                "allWeightedLinks": all_weighted_links,
                "allNodeIds": [
                    int(node_id) for node_id in sorted(panel["node_data"])
                ],
                "allLinks": [
                    [int(source), int(target)]
                    for source, target in sorted(panel["edge_counts"])
                ],
                "totalNodes": len(panel["node_data"]),
                "totalEdges": len(panel["edge_counts"]),
                "overlapNodeDistances": [
                    [int(node_id), float(distance)]
                    for node_id, distance in sorted(
                        panel.get("overlap_node_distances", {}).items()
                    )
                ],
                "overlapLinkDistances": [
                    [int(source), int(target), float(distance)]
                    for (source, target), distance in sorted(
                        panel.get("overlap_edge_distances", {}).items()
                    )
                ],
                "overlapTolerance": panel.get("overlap_tolerance"),
                "overlapMaxTolerance": panel.get("overlap_max_tolerance"),
            }
        )
    payload = {
        "experiment": experiment_name,
        "minimize": minimize,
        "sampleCount": sample_count,
        "sampleSeed": sample_seed,
        "sampleSource": sample_source,
        "solutionDimension": solution_dimension,
        "maxVisualizedNodes": max_visualized_nodes,
        "basinCountFilename": basin_count_filename,
        "viewLabel": view_label,
        "colorLabel": color_label,
        "optimizationLabel": optimization_label,
        "adjacencyDescription": adjacency_description,
        "arrowDescription": arrow_description,
        "overlapLabel": overlap_label,
        "landscapes": [
            {
                "id": "fitness",
                "label": (
                    "Fitness space (MDS)"
                    if has_multiobjective_fitness
                    else "Fitness scale (1D)"
                ),
                "dimensions": 2 if has_multiobjective_fitness else 1,
            },
            {"id": "search", "label": "Original search space (MDS)", "dimensions": 2},
            *(
                [{"id": "population", "label": "Whole-population space (MDS)", "dimensions": 2}]
                if population_shape is not None
                else []
            ),
        ],
        "populationShape": list(population_shape) if population_shape else None,
        "panels": payload_panels,
    }
    data_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = _LON_RADIUS_HTML.replace("__LON_DATA__", data_json)
    path.write_text(html, encoding="utf-8")


_LON_RADIUS_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Interactive objective-sampled LON</title>
<script src="https://cdn.jsdelivr.net/npm/d3@7/dist/d3.min.js"></script>
<style>
:root { --ink:#18212f; --muted:#667085; --line:#d5dce8; --panel:#fff; --page:#f5f7fb; --accent:#0f766e; }
* { box-sizing:border-box; }
body { margin:0; background:var(--page); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
main { display:grid; grid-template-columns:minmax(0,1fr) 300px; min-height:100vh; }
#graph { width:100%; height:100vh; background:var(--panel); display:block; }
aside { border-left:1px solid var(--line); padding:18px; background:#fbfcfe; overflow:auto; }
h1 { margin:0 0 6px; font-size:18px; } p { color:var(--muted); font-size:13px; line-height:1.45; }
label { display:grid; gap:6px; margin:18px 0; color:var(--muted); font-size:13px; }
select,input,button { width:100%; min-height:36px; border:1px solid #b8c2d6; border-radius:6px; background:#fff; color:var(--ink); font:inherit; padding:6px 8px; }
button { cursor:pointer; } button:hover,select:hover,input:hover { border-color:var(--accent); }
.button-row { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
.artifact-link { display:block; margin:12px 0 18px; color:var(--accent); font-size:13px; font-weight:600; }
.metric { display:flex; justify-content:space-between; gap:12px; margin:8px 0; font-size:13px; color:var(--muted); }
.metric strong { color:var(--ink); } .legend { margin-top:20px; padding-top:14px; border-top:1px solid var(--line); }
.node { stroke:#111827; stroke-width:.7px; cursor:grab; } .node:active { cursor:grabbing; }
.node.match { stroke:#ea580c; stroke-width:3px; } .node.dim { opacity:.2; }
.link.match { stroke:#ea580c; } .link.dim { opacity:.08; }
.link { stroke:#667085; fill:none; } #tooltip { position:fixed; pointer-events:none; display:none; z-index:5; background:#111827; color:#fff; border-radius:5px; padding:7px 9px; font-size:12px; box-shadow:0 4px 14px #0003; }
.notice { padding:10px; border-radius:6px; background:#fff7ed; color:#9a3412; font-size:12px; }
.landscape-axis text { fill:var(--muted); font-size:11px; } .landscape-axis path,.landscape-axis line { stroke:#98a2b3; }
@media (max-width:800px) { main { grid-template-columns:1fr; } #graph { height:72vh; } aside { border-left:0; border-top:1px solid var(--line); } }
</style>
</head>
<body>
<main>
<svg id="graph" aria-label="Interactive local optima network"></svg>
<aside>
  <h1 id="title"></h1>
  <p id="view-description"></p>
  <div class="legend">
    <div class="metric"><span>Samples</span><strong id="sample-count"></strong></div>
    <div class="metric"><span>Sample source</span><strong id="sample-source"></strong></div>
    <div class="metric"><span>Sampling seed</span><strong id="sample-seed"></strong></div>
    <div class="metric"><span>Solution dimensions</span><strong id="solution-dimension"></strong></div>
    <div class="metric"><span>Optimization</span><strong id="optimization"></strong></div>
    <div class="metric"><span>Views</span><strong id="radius-count"></strong></div>
    <div class="metric"><span>Display limit</span><strong id="display-limit"></strong></div>
  </div>
  <label>Assignment view<select id="radius"></select></label>
  <label>Highlight overlap with<select id="compare-radius"><option value="">None</option></select></label>
  <div id="overlap-controls" hidden>
    <label>Maximum representative distance
      <input id="overlap-slider" type="range" min="0" step="any">
    </label>
    <div class="metric"><span>Distance threshold</span><strong id="overlap-value">—</strong></div>
  </div>
  <label>Node display limit<input id="node-limit" type="number" min="1" step="1"></label>
  <div class="button-row"><button id="apply-limit">Apply limit</button><button id="show-all">Show all</button></div>
  <button id="reset">Reset zoom and layout</button>
  <label>Fixed landscape<select id="landscape"></select></label>
  <button id="open-landscape">Open fixed landscape view</button>
  <a class="artifact-link" id="basin-count-link">View radius–basin count PNG</a>
  <div class="metric"><span>Displayed nodes</span><strong id="shown-nodes"></strong></div>
  <div class="metric"><span>All inferred nodes</span><strong id="all-nodes"></strong></div>
  <div class="metric"><span>Displayed edges</span><strong id="shown-edges"></strong></div>
  <div class="metric"><span>All inferred edges</span><strong id="all-edges"></strong></div>
  <div class="metric"><span>Matching displayed nodes</span><strong id="matching-nodes">—</strong></div>
  <div class="metric"><span>Matching displayed edges</span><strong id="matching-edges">—</strong></div>
  <div class="metric"><span>Overlap tolerance</span><strong id="overlap-tolerance">—</strong></div>
  <div class="legend">
    <p><strong>Node color:</strong> <span id="color-description"></span></p>
    <p><strong>Node size:</strong> samples assigned to the basin.</p>
    <p><strong>Cross-basin adjacency:</strong> <span id="adjacency-description"></span></p>
    <p><strong>Arrow direction and weight:</strong> <span id="arrow-description"></span></p>
    <p><strong>Orange highlight:</strong> the same basin-representative sample or directed edge also exists at the selected comparison radius.</p>
    <p id="interaction-description"><strong>Interaction:</strong> drag nodes; scroll to zoom; drag the background to pan; hover for details.</p>
    <p class="notice">D3 is loaded from jsDelivr, so opening this file requires internet access.</p>
  </div>
</aside>
</main>
<div id="tooltip"></div>
<script>
const DATA=__LON_DATA__;
const svg=d3.select("#graph"), selector=d3.select("#radius"), compareSelector=d3.select("#compare-radius"), limitInput=d3.select("#node-limit"), overlapSlider=d3.select("#overlap-slider"), landscapeSelector=d3.select("#landscape"), overlapControls=document.getElementById("overlap-controls"), tooltip=d3.select("#tooltip");
const viewParameters=new URLSearchParams(location.hash.slice(1)), initialLandscape=viewParameters.get("landscape"), initialPanel=Math.max(0,Math.min(DATA.panels.length-1,+(viewParameters.get("panel")||0)));
let landscapeMode=initialLandscape;
let simulation, zoomBehavior, nodeLimit=Math.max(1,+(viewParameters.get("limit")||DATA.maxVisualizedNodes)), initialSettings=true;
document.getElementById("title").textContent=`${DATA.experiment}: ${DATA.viewLabel}`;
const updateViewDescription=()=>{document.getElementById("view-description").textContent=landscapeMode?`Fixed ${DATA.landscapes.find(item=>item.id===landscapeMode)?.label||landscapeMode} view; node positions are anchored and do not depend on graph connectivity.`:"Force-directed view; node positions are determined by graph connectivity, not PCA or solution-space distance.";};
updateViewDescription();
if(landscapeMode){document.getElementById("open-landscape").hidden=true;document.getElementById("interaction-description").innerHTML="<strong>Interaction:</strong> scroll to zoom; drag the background to pan; hover for details. Node positions are fixed.";}
document.getElementById("sample-count").textContent=DATA.sampleCount;
document.getElementById("sample-source").textContent=DATA.sampleSource;
document.getElementById("sample-seed").textContent=DATA.sampleSeed ?? "Not applicable";
document.getElementById("solution-dimension").textContent=DATA.solutionDimension;
document.getElementById("optimization").textContent=DATA.optimizationLabel||(DATA.minimize?"minimize":"maximize");
document.getElementById("radius-count").textContent=DATA.panels.length;
document.getElementById("display-limit").textContent=DATA.maxVisualizedNodes;
document.getElementById("basin-count-link").href=DATA.basinCountFilename;
document.getElementById("color-description").textContent=DATA.colorLabel==="Pareto layer"?"global Pareto layer; layer 0 is yellow.":"objective value; yellow is better.";
document.getElementById("adjacency-description").textContent=DATA.adjacencyDescription||"For every unique sampled solution, the analyzer measures Euclidean distance in the original solution space to every other sample. Samples within the current radius are neighbors. Different basin assignments create cross-basin incidences.";
document.getElementById("arrow-description").textContent=DATA.arrowDescription||"Incidences for the same basin pair are combined into one arrow, directed from the worse basin representative to the better one. Width and opacity encode ordered sample-neighbor incidence count.";
DATA.panels.forEach((panel,index)=>selector.append("option").attr("value",index).text(panel.label));
selector.property("value",initialPanel);
DATA.landscapes.forEach(item=>landscapeSelector.append("option").attr("value",item.id).text(item.label));
if(landscapeMode)landscapeSelector.property("value",landscapeMode);
landscapeSelector.on("change",()=>{if(landscapeMode){landscapeMode=landscapeSelector.property("value");updateViewDescription();render(+selector.property("value"));}});
selector.on("change",()=>render(+selector.property("value")));
document.getElementById("reset").addEventListener("click",()=>render(+selector.property("value")));
document.getElementById("apply-limit").addEventListener("click",()=>{nodeLimit=Math.max(1,Math.floor(+limitInput.property("value")||1));render(+selector.property("value"));});
document.getElementById("show-all").addEventListener("click",()=>{nodeLimit=DATA.panels[+selector.property("value")].totalNodes;render(+selector.property("value"));});
limitInput.on("keydown",event=>{if(event.key==="Enter"){nodeLimit=Math.max(1,Math.floor(+limitInput.property("value")||1));render(+selector.property("value"));}});
document.getElementById("open-landscape").addEventListener("click",()=>{const parameters=new URLSearchParams({landscape:landscapeSelector.property("value"),panel:selector.property("value"),limit:String(nodeLimit),compare:compareSelector.property("value"),tolerance:overlapSlider.property("value")});window.open(`${location.href.split("#")[0]}#${parameters}`,"_blank","noopener");});
const formatDistance=value=>Number.isFinite(value)?Number(value.toPrecision(5)).toString():"—";

function render(index) {
  if (simulation) simulation.stop();
  svg.selectAll("*").remove();
  const panel=DATA.panels[index], width=svg.node().clientWidth, height=svg.node().clientHeight, effectiveLimit=Math.min(nodeLimit,panel.totalNodes);
  const previousComparison=compareSelector.property("value");
  compareSelector.selectAll("option").remove();
  compareSelector.append("option").attr("value","").text("None");
  DATA.panels.forEach((candidate,candidateIndex)=>{if(candidateIndex!==index)compareSelector.append("option").attr("value",candidateIndex).text(`radius = ${candidate.radius}`);});
  if(DATA.overlapLabel)compareSelector.append("option").attr("value","external-overlap").text(DATA.overlapLabel);
  const requestedComparison=initialSettings?viewParameters.get("compare"):previousComparison;
  if(requestedComparison!==null&&requestedComparison!==""&&requestedComparison!==String(index))compareSelector.property("value",requestedComparison);
  else if(DATA.overlapLabel)compareSelector.property("value","external-overlap");
  d3.select("#overlap-tolerance").text(panel.overlapTolerance??"—");
  const overlapMaximum=panel.overlapMaxTolerance??panel.overlapTolerance??1, overlapStep=overlapMaximum>0?overlapMaximum/250:1;
  overlapSlider.attr("max",overlapMaximum).attr("step",overlapStep).property("value",panel.overlapTolerance??0);
  if(initialSettings&&viewParameters.has("tolerance"))overlapSlider.property("value",viewParameters.get("tolerance"));
  d3.select("#overlap-value").text(formatDistance(+overlapSlider.property("value")));
  limitInput.attr("max",panel.totalNodes).property("value",effectiveLimit);
  const nodes=panel.allNodes.slice(0,effectiveLimit).map(d=>({...d})), visibleNodeIds=new Set(nodes.map(d=>d.id)), links=panel.allWeightedLinks.filter(d=>visibleNodeIds.has(d.source)&&visibleNodeIds.has(d.target)).map(d=>({...d}));
  d3.select("#shown-nodes").text(nodes.length); d3.select("#all-nodes").text(panel.totalNodes);
  d3.select("#shown-edges").text(links.length); d3.select("#all-edges").text(panel.totalEdges);
  const root=svg.append("g");
  zoomBehavior=d3.zoom().scaleExtent([.15,8]).on("zoom",event=>root.attr("transform",event.transform));
  svg.call(zoomBehavior).call(zoomBehavior.transform,d3.zoomIdentity);
  const defs=svg.append("defs");
  defs.append("marker").attr("id","arrow").attr("viewBox","0 -5 10 10").attr("refX",13).attr("refY",0).attr("markerWidth",5).attr("markerHeight",5).attr("orient","auto").append("path").attr("d","M0,-5L10,0L0,5").attr("fill","#667085");
  defs.append("marker").attr("id","arrow-match").attr("viewBox","0 -5 10 10").attr("refX",13).attr("refY",0).attr("markerWidth",5).attr("markerHeight",5).attr("orient","auto").append("path").attr("d","M0,-5L10,0L0,5").attr("fill","#ea580c");
  const objectiveExtent=d3.extent(nodes,d=>d.objective), maxAssigned=d3.max(nodes,d=>d.assignedSamples)||1, maxWeight=d3.max(links,d=>d.weight)||1;
  const degree=new Map(nodes.map(d=>[d.id,0]));
  links.forEach(d=>{degree.set(d.source,(degree.get(d.source)||0)+1);degree.set(d.target,(degree.get(d.target)||0)+1);});
  const color=t=>d3.interpolateViridis(DATA.minimize?1-t:t);
  const colorScale=d3.scaleSequential().domain(objectiveExtent).interpolator(color);
  const radius=d=>4+12*Math.sqrt(d.assignedSamples/maxAssigned);
  const link=root.append("g").selectAll("line").data(links).join("line").attr("class","link").attr("marker-end","url(#arrow)").attr("stroke-width",d=>.5+3*d.weight/maxWeight).attr("stroke-opacity",d=>.18+.62*d.weight/maxWeight);
  const node=root.append("g").selectAll("circle").data(nodes).join("circle").attr("class","node").attr("r",radius).attr("fill",d=>colorScale(d.objective)).on("mousemove",(event,d)=>tooltip.style("display","block").style("left",`${event.clientX+12}px`).style("top",`${event.clientY+12}px`).html(`Basin ${d.id}<br>${DATA.colorLabel}: ${d.objective}<br>Assigned samples: ${d.assignedSamples}`)).on("mouseleave",()=>tooltip.style("display","none"));
  const applyComparison=()=>{ const comparisonValue=compareSelector.property("value"), external=comparisonValue==="external-overlap"; overlapControls.hidden=!external; if(comparisonValue===""){node.classed("match",false).classed("dim",false);link.classed("match",false).classed("dim",false).attr("marker-end","url(#arrow)");d3.select("#matching-nodes").text("—");d3.select("#matching-edges").text("—");return;} const comparison=external?null:DATA.panels[+comparisonValue], threshold=+overlapSlider.property("value"), matchingNodeIds=new Set(external?panel.overlapNodeDistances.filter(d=>d[1]<=threshold).map(d=>d[0]):comparison.allNodeIds), matchingLinkKeys=new Set((external?panel.overlapLinkDistances.filter(d=>d[2]<=threshold):comparison.allLinks).map(d=>`${d[0]}->${d[1]}`)); if(external)d3.select("#overlap-value").text(formatDistance(threshold)); let nodeMatches=0,edgeMatches=0; node.classed("match",d=>{const match=matchingNodeIds.has(d.id);if(match)nodeMatches+=1;return match;}).classed("dim",d=>!matchingNodeIds.has(d.id)); link.classed("match",d=>{const source=typeof d.source==="object"?d.source.id:d.source,target=typeof d.target==="object"?d.target.id:d.target,match=matchingLinkKeys.has(`${source}->${target}`);if(match)edgeMatches+=1;return match;}).classed("dim",d=>{const source=typeof d.source==="object"?d.source.id:d.source,target=typeof d.target==="object"?d.target.id:d.target;return !matchingLinkKeys.has(`${source}->${target}`);}).attr("marker-end",d=>{const source=typeof d.source==="object"?d.source.id:d.source,target=typeof d.target==="object"?d.target.id:d.target;return matchingLinkKeys.has(`${source}->${target}`)?"url(#arrow-match)":"url(#arrow)";}); d3.select("#matching-nodes").text(nodeMatches);d3.select("#matching-edges").text(edgeMatches);};
  compareSelector.on("change",applyComparison);
  overlapSlider.on("input",applyComparison);
  const updatePositions=()=>{ link.attr("x1",d=>d.source.x).attr("y1",d=>d.source.y).attr("x2",d=>d.target.x).attr("y2",d=>d.target.y); node.attr("cx",d=>d.x).attr("cy",d=>d.y); };
  const fitGraph=()=>{ const bounds=root.node().getBBox(); if(!bounds.width||!bounds.height)return; const padding=48, scale=Math.min((width-2*padding)/bounds.width,(height-2*padding)/bounds.height,2), tx=width/2-scale*(bounds.x+bounds.width/2), ty=height/2-scale*(bounds.y+bounds.height/2); svg.call(zoomBehavior.transform,d3.zoomIdentity.translate(tx,ty).scale(scale)); };
  if(landscapeMode){
    const landscape=DATA.landscapes.find(item=>item.id===landscapeMode)||DATA.landscapes[0], xExtent=d3.extent(nodes,d=>d.positions[landscape.id][0]), yExtent=d3.extent(nodes,d=>d.positions[landscape.id][1]), padded=extent=>extent[0]===extent[1]?[extent[0]-1,extent[1]+1]:extent;
    const x=d3.scaleLinear().domain(padded(xExtent)).range([80,width-45]), y=landscape.dimensions===1?()=>height/2:d3.scaleLinear().domain(padded(yExtent)).range([height-65,35]);
    nodes.forEach(d=>{d.x=x(d.positions[landscape.id][0]);d.y=landscape.dimensions===1?height/2:y(d.positions[landscape.id][1]);});
    const byId=new Map(nodes.map(d=>[d.id,d]));links.forEach(d=>{d.source=byId.get(d.source);d.target=byId.get(d.target);});
    root.append("g").attr("class","landscape-axis").attr("transform",`translate(0,${landscape.dimensions===1?height/2:height-45})`).call(d3.axisBottom(x));
    if(landscape.dimensions===2)root.append("g").attr("class","landscape-axis").attr("transform","translate(60,0)").call(d3.axisLeft(y));
    updatePositions();
  }else{
    simulation=d3.forceSimulation(nodes).randomSource(d3.randomLcg(.42)).force("link",d3.forceLink(links).id(d=>d.id).distance(70).strength(.25)).force("charge",d3.forceManyBody().strength(d=>(degree.get(d.id)||0)>0?-110:-20)).force("center",d3.forceCenter(width/2,height/2)).force("x",d3.forceX(width/2).strength(.045)).force("y",d3.forceY(height/2).strength(.045)).force("collision",d3.forceCollide().radius(d=>radius(d)+3)).on("tick",updatePositions);
    simulation.stop();
    const settlingTicks=Math.ceil(Math.log(simulation.alphaMin())/Math.log(1-simulation.alphaDecay()));
    for(let tick=0;tick<settlingTicks;tick+=1)simulation.tick();
    updatePositions();requestAnimationFrame(fitGraph);
  }
  applyComparison();
  if(!landscapeMode)node.call(d3.drag().on("start",(event,d)=>{if(!event.active)simulation.alphaTarget(.3).restart();d.fx=d.x;d.fy=d.y;}).on("drag",(event,d)=>{d.fx=event.x;d.fy=event.y;}).on("end",(event,d)=>{if(!event.active)simulation.alphaTarget(0);d.fx=null;d.fy=null;}));
  initialSettings=false;
}
render(initialPanel);
</script>
</body>
</html>
"""


def select_visualized_nodes(
    node_data: dict[int, dict[str, Any]],
    edge_counts: dict[tuple[int, int], int],
    max_nodes: int,
    minimize: bool,
) -> list[int]:
    if max_nodes <= 0 or len(node_data) <= max_nodes:
        return sorted(node_data)

    edge_nodes = {node_id for edge in edge_counts for node_id in edge}

    def score(node_id: int) -> tuple[float, float, float, float]:
        data = node_data[node_id]
        value_score = -data["value"] if minimize else data["value"]
        return (
            float(data["visits"]),
            float(node_id in edge_nodes),
            float(data["assigned_samples"]),
            float(value_score),
        )

    ranked = sorted(node_data, key=score, reverse=True)
    return sorted(ranked[:max_nodes])
