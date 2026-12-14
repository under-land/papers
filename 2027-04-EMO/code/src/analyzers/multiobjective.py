from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from src.experiment import Experiment, JsonDict

from .base import Analyzer, AnalyzerLevel
from .common import completed_run_dirs
from .pca import (
    load_trace_steps,
    numeric_vector,
    pad_sample,
    padded_limits,
    write_metadata,
)

import matplotlib.pyplot as plt


__all__ = [
    "ExperimentParetoOnionAnalyzer",
    "InteractiveExperimentParetoOnionAnalyzer",
    "InteractiveParetoOnionAnalyzer",
    "MultiObjectiveProgressAnalyzer",
    "ParetoOnionAnalyzer",
    "PairwiseParetoAnalyzer",
]


@dataclass
class MultiObjectiveProgressAnalyzer(Analyzer):
    name: str = "multi_objective_progress"
    level: AnalyzerLevel = "run"
    output_filename: str = "multi_objective_progress.png"
    dpi: int = 140

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        analysis_dir = run_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = analysis_dir / f"{self.name}.json"

        problem = getattr(experiment, "problem", None)
        if problem is None or not hasattr(problem, "evaluate"):
            write_metadata(
                metadata_path,
                self.skipped("Experiment does not expose an evaluable problem."),
            )
            return

        objective_count = int(getattr(problem, "objective_count", 1))
        if objective_count <= 1:
            write_metadata(
                metadata_path,
                self.skipped("Experiment problem is not multi-objective."),
            )
            return

        steps = load_trace_steps(run_dir / "trace.jsonl")
        if not steps:
            write_metadata(metadata_path, self.skipped("No trace steps were found."))
            return

        evaluations, current_best = objective_best_by_step(
            steps,
            problem,
            objective_count,
        )
        if len(evaluations) == 0:
            write_metadata(
                metadata_path,
                self.skipped("No finite objective vectors could be evaluated."),
            )
            return

        objectives_minimize = objective_directions(problem, objective_count)
        best_so_far_values = best_so_far_by_objective(
            current_best,
            objectives_minimize,
        )
        objective_names = objective_labels(problem, objective_count)

        output_path = analysis_dir / self.output_filename
        save_multi_objective_progress_plot(
            output_path,
            evaluations,
            best_so_far_values,
            objective_names,
            objectives_minimize,
            title=f"{run_dir.name}: per-objective best-so-far",
            dpi=self.dpi,
        )
        write_metadata(
            metadata_path,
            {
                "status": "complete",
                "output": str(output_path.relative_to(run_dir)),
                "steps": int(len(evaluations)),
                "objective_count": objective_count,
                "objective_names": objective_names,
                "objectives_minimize": objectives_minimize,
                "final_best_per_objective": best_so_far_values[-1].tolist(),
                "limitations": [
                    (
                        "This plot is a quick scalar projection of a "
                        "multi-objective run."
                    ),
                    (
                        "It tracks the best value achieved for each objective "
                        "independently, not Pareto-front quality."
                    ),
                    (
                        "A run can improve this plot while still losing "
                        "important tradeoff diversity."
                    ),
                ],
            },
        )

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        raise NotImplementedError(
            "MultiObjectiveProgressAnalyzer is a run-level analyzer."
        )

    def skipped(self, reason: str) -> JsonDict:
        return {
            "status": "skipped",
            "reason": reason,
            "limitations": [
                (
                    "This analyzer requires a multi-objective problem and "
                    "trace steps with evaluable current_solutions."
                )
            ],
        }


@dataclass
class PairwiseParetoAnalyzer(Analyzer):
    name: str = "pairwise_pareto"
    level: AnalyzerLevel = "run"
    output_filename: str = "pairwise_pareto.png"
    dpi: int = 150
    point_size: float = 14.0

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        analysis_dir = run_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = analysis_dir / f"{self.name}.json"

        problem = getattr(experiment, "problem", None)
        objective_count = int(getattr(problem, "objective_count", 1))
        if problem is None or not hasattr(problem, "evaluate"):
            write_metadata(
                metadata_path,
                self.skipped("Experiment does not expose an evaluable problem."),
            )
            return
        if objective_count <= 1:
            write_metadata(
                metadata_path,
                self.skipped("Experiment problem is not multi-objective."),
            )
            return

        objective_matrix, sample_source = load_sampled_objectives(
            run_dir,
            problem,
            objective_count,
        )
        if objective_matrix.size == 0:
            write_metadata(
                metadata_path,
                self.skipped("No finite sampled objective vectors were found."),
            )
            return

        objectives_minimize = objective_directions(problem, objective_count)
        objective_names = objective_labels(problem, objective_count)
        global_front_mask = pareto_front_mask(
            objective_matrix,
            objectives_minimize,
        )

        output_path = analysis_dir / self.output_filename
        pair_metadata = save_pairwise_pareto_plot(
            output_path,
            objective_matrix,
            global_front_mask,
            objective_names,
            objectives_minimize,
            title=f"{run_dir.name}: pairwise Pareto projections",
            point_size=self.point_size,
            dpi=self.dpi,
        )
        write_metadata(
            metadata_path,
            {
                "status": "complete",
                "output": str(output_path.relative_to(run_dir)),
                "sample_source": sample_source,
                "samples": int(objective_matrix.shape[0]),
                "objective_count": objective_count,
                "objective_names": objective_names,
                "objectives_minimize": objectives_minimize,
                "global_pareto_points": int(np.count_nonzero(global_front_mask)),
                "pairs": pair_metadata,
                "limitations": [
                    (
                        "Pairwise Pareto fronts are computed after projecting "
                        "samples to each objective pair."
                    ),
                    (
                        "A point can be globally nondominated while being "
                        "dominated in a two-objective projection. The plot marks "
                        "global-front membership separately from pairwise-front "
                        "membership so this difference is visible."
                    ),
                    (
                        "This plot shows sampled objective vectors only; it does "
                        "not infer unsampled parts of the Pareto front."
                    ),
                ],
            },
        )

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        raise NotImplementedError("PairwiseParetoAnalyzer is a run-level analyzer.")

    def skipped(self, reason: str) -> JsonDict:
        return {
            "status": "skipped",
            "reason": reason,
            "limitations": [
                (
                    "This analyzer requires a multi-objective problem and "
                    "recorded sampled objective vectors or evaluable trace "
                    "solutions."
                )
            ],
        }


@dataclass
class ParetoOnionAnalyzer(Analyzer):
    name: str = "pareto_onion"
    level: AnalyzerLevel = "run"
    output_filename: str = "pareto_onion.svg"
    data_filename: str = "pareto_onion_data.json"
    dpi: int = 150
    point_size: float = 22.0

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        analysis_dir = run_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = analysis_dir / f"{self.name}.json"

        problem = getattr(experiment, "problem", None)
        objective_count = int(getattr(problem, "objective_count", 1))
        if problem is None or not hasattr(problem, "evaluate"):
            write_metadata(
                metadata_path,
                self.skipped("Experiment does not expose an evaluable problem."),
            )
            return
        if objective_count <= 1:
            write_metadata(
                metadata_path,
                self.skipped("Experiment problem is not multi-objective."),
            )
            return

        samples, sample_source = load_sampled_solution_objectives(
            run_dir,
            problem,
            objective_count,
        )
        if not samples:
            write_metadata(
                metadata_path,
                self.skipped(
                    "No finite sampled objective vectors with numeric solutions "
                    "were found."
                ),
            )
            return

        objectives_minimize = objective_directions(problem, objective_count)
        objective_names = objective_labels(problem, objective_count)
        solutions = [sample["solution_vector"] for sample in samples]
        width = max(solution.shape[0] for solution in solutions)
        solution_matrix = np.vstack(
            [pad_sample(solution, width) for solution in solutions]
        )
        objective_matrix = np.vstack([sample["objectives"] for sample in samples])

        pca_coordinates, component, center, variance = project_one_dimensional_pca(
            solution_matrix
        )
        layers = pareto_onion_layers(objective_matrix, objectives_minimize)
        edges = pareto_onion_edges(objective_matrix, layers, objectives_minimize)

        data_path = analysis_dir / self.data_filename
        visualization_data = pareto_onion_visualization_data(
            samples,
            pca_coordinates,
            layers,
            edges,
            objective_names,
            objectives_minimize,
            component,
            center,
            variance,
            sample_source,
        )
        write_metadata(data_path, visualization_data)

        output_path = analysis_dir / self.output_filename
        save_pareto_onion_plot(
            output_path,
            pca_coordinates,
            layers,
            edges,
            title=f"{run_dir.name}: Pareto onion",
            point_size=self.point_size,
            dpi=self.dpi,
        )
        write_metadata(
            metadata_path,
            {
                "status": "complete",
                "output": str(output_path.relative_to(run_dir)),
                "data": str(data_path.relative_to(run_dir)),
                "sample_source": sample_source,
                "samples": len(samples),
                "objective_count": objective_count,
                "objective_names": objective_names,
                "objectives_minimize": objectives_minimize,
                "layer_count": int(np.max(layers)) + 1,
                "layer_sizes": [
                    int(np.count_nonzero(layers == layer))
                    for layer in range(int(np.max(layers)) + 1)
                ],
                "original_dimension": int(width),
                "pca_center": center.tolist(),
                "pca_component": component.tolist(),
                "explained_variance": float(variance),
                "limitations": [
                    (
                        "Pareto onion layers are computed from sampled objective "
                        "vectors only; unsampled regions are not inferred."
                    ),
                    (
                        "The horizontal coordinate is a one-dimensional PCA "
                        "projection of numeric solution vectors, not objective "
                        "space."
                    ),
                    (
                        "Dominance edges connect each sample to dominators in the "
                        "previous onion layer when present, otherwise to earlier "
                        "layers."
                    ),
                ],
            },
        )

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        raise NotImplementedError("ParetoOnionAnalyzer is a run-level analyzer.")

    def skipped(self, reason: str) -> JsonDict:
        return {
            "status": "skipped",
            "reason": reason,
            "limitations": [
                (
                    "This analyzer requires a multi-objective problem plus "
                    "sampled objective vectors with numeric solution vectors."
                )
            ],
        }


@dataclass
class InteractiveParetoOnionAnalyzer(ParetoOnionAnalyzer):
    name: str = "interactive_pareto_onion"
    html_filename: str = "pareto_onion_interactive.html"
    max_interactive_nodes: int = 2000
    max_nodes_per_layer: int = 300
    compaction_seed: int = 0

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        super().analyze_run(experiment, run_dir)

        analysis_dir = run_dir / "analysis"
        metadata_path = analysis_dir / f"{self.name}.json"
        data_path = analysis_dir / self.data_filename
        if not metadata_path.exists():
            return
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        if metadata.get("status") != "complete":
            return
        if not data_path.exists():
            return

        with data_path.open("r", encoding="utf-8") as handle:
            visualization_data = json.load(handle)
        if visualization_data.get("schema") != "alice.pareto_onion.v1":
            return

        html_path = analysis_dir / self.html_filename
        interactive_data = compact_pareto_onion_interactive_data(
            visualization_data,
            max_nodes=self.max_interactive_nodes,
            max_nodes_per_layer=self.max_nodes_per_layer,
            seed=self.compaction_seed,
        )
        save_interactive_pareto_onion_html(
            html_path,
            interactive_data,
            title=f"{run_dir.name}: interactive Pareto onion",
        )

        metadata["interactive_output"] = str(html_path.relative_to(run_dir))
        metadata["interactive_compaction"] = interactive_data["compaction"]
        metadata["interaction"] = (
            "Click a node to highlight directed dominance chains upward to "
            "dominating layers and downward to dominated layers; click the "
            "background or Reset to show the full onion again."
        )
        write_metadata(metadata_path, metadata)


@dataclass
class ExperimentParetoOnionAnalyzer(Analyzer):
    name: str = "experiment_pareto_onion"
    level: AnalyzerLevel = "experiment"
    output_filename: str = "experiment_pareto_onion.svg"
    data_filename: str = "experiment_pareto_onion_data.json"
    dpi: int = 150
    point_size: float = 20.0

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        raise NotImplementedError(
            "ExperimentParetoOnionAnalyzer is an experiment-level analyzer."
        )

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        analysis_dir = experiment_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = analysis_dir / f"{self.name}.json"

        problem = getattr(experiment, "problem", None)
        objective_count = int(getattr(problem, "objective_count", 1))
        if problem is None or not hasattr(problem, "evaluate"):
            write_metadata(
                metadata_path,
                self.skipped("Experiment does not expose an evaluable problem."),
            )
            return
        if objective_count <= 1:
            write_metadata(
                metadata_path,
                self.skipped("Experiment problem is not multi-objective."),
            )
            return

        run_samples = []
        all_samples = []
        for run_dir in completed_run_dirs(experiment_dir):
            samples, sample_source = load_sampled_solution_objectives(
                run_dir,
                problem,
                objective_count,
            )
            if not samples:
                continue
            run_index = len(run_samples)
            run_label = run_dir.name
            for sample in samples:
                sample["run_index"] = run_index
                sample["run_label"] = run_label
                sample["run_sample_source"] = sample_source
            run_samples.append(
                {
                    "run_index": run_index,
                    "run_label": run_label,
                    "sample_source": sample_source,
                    "samples": samples,
                }
            )
            all_samples.extend(samples)

        if not all_samples:
            write_metadata(
                metadata_path,
                self.skipped(
                    "No completed runs with finite objective vectors and numeric "
                    "solutions were found."
                ),
            )
            return

        objectives_minimize = objective_directions(problem, objective_count)
        objective_names = objective_labels(problem, objective_count)
        solutions = [sample["solution_vector"] for sample in all_samples]
        width = max(solution.shape[0] for solution in solutions)
        solution_matrix = np.vstack(
            [pad_sample(solution, width) for solution in solutions]
        )
        objective_matrix = np.vstack([sample["objectives"] for sample in all_samples])
        run_indices = np.array(
            [int(sample["run_index"]) for sample in all_samples],
            dtype=int,
        )

        pca_coordinates, component, center, variance = project_one_dimensional_pca(
            solution_matrix
        )
        layers = pareto_onion_layers(objective_matrix, objectives_minimize)
        edges = pareto_onion_edges(objective_matrix, layers, objectives_minimize)
        edge_scopes = classify_edge_scopes(edges, run_indices)

        data_path = analysis_dir / self.data_filename
        visualization_data = experiment_pareto_onion_visualization_data(
            all_samples,
            run_samples,
            pca_coordinates,
            layers,
            edges,
            edge_scopes,
            objective_names,
            objectives_minimize,
            component,
            center,
            variance,
        )
        write_metadata(data_path, visualization_data)

        run_labels = [str(item["run_label"]) for item in run_samples]
        output_path = analysis_dir / self.output_filename
        save_pareto_onion_plot(
            output_path,
            pca_coordinates,
            layers,
            edges,
            title=f"{experiment_dir.name}: experiment Pareto onion",
            point_size=self.point_size,
            dpi=self.dpi,
            sample_groups=run_indices,
            group_labels=run_labels,
            edge_scopes=edge_scopes,
        )

        layer_count = int(np.max(layers)) + 1
        write_metadata(
            metadata_path,
            {
                "status": "complete",
                "output": str(output_path.relative_to(experiment_dir)),
                "data": str(data_path.relative_to(experiment_dir)),
                "runs": len(run_samples),
                "included_runs": run_labels,
                "samples": len(all_samples),
                "samples_by_run": [
                    {
                        "run": str(item["run_label"]),
                        "sample_source": str(item["sample_source"]),
                        "samples": len(item["samples"]),
                    }
                    for item in run_samples
                ],
                "objective_count": objective_count,
                "objective_names": objective_names,
                "objectives_minimize": objectives_minimize,
                "layer_count": layer_count,
                "layer_sizes": [
                    int(np.count_nonzero(layers == layer))
                    for layer in range(layer_count)
                ],
                "dominance_edges": len(edges),
                "within_run_edges": edge_scopes.count("within_run"),
                "cross_run_edges": edge_scopes.count("cross_run"),
                "original_dimension": int(width),
                "pca_center": center.tolist(),
                "pca_component": component.tolist(),
                "explained_variance": float(variance),
                "limitations": [
                    (
                        "Pareto onion layers and PCA are fitted to the union of "
                        "all included completed-run samples."
                    ),
                    (
                        "Cross-run dominance edges represent relationships that "
                        "can only be seen after comparing samples from different "
                        "runs."
                    ),
                    (
                        "The horizontal coordinate is a one-dimensional PCA "
                        "projection of numeric solution vectors, not objective "
                        "space."
                    ),
                ],
            },
        )

    def skipped(self, reason: str) -> JsonDict:
        return {
            "status": "skipped",
            "reason": reason,
            "limitations": [
                (
                    "This analyzer requires a multi-objective problem and "
                    "completed runs with sampled objective vectors plus numeric "
                    "solution vectors."
                )
            ],
        }


@dataclass
class InteractiveExperimentParetoOnionAnalyzer(ExperimentParetoOnionAnalyzer):
    name: str = "interactive_experiment_pareto_onion"
    html_filename: str = "experiment_pareto_onion_interactive.html"
    max_interactive_nodes: int = 2000
    max_nodes_per_layer: int = 300
    compaction_seed: int = 0

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        super().analyze_experiment(experiment, experiment_dir)

        analysis_dir = experiment_dir / "analysis"
        metadata_path = analysis_dir / f"{self.name}.json"
        data_path = analysis_dir / self.data_filename
        if not metadata_path.exists():
            return
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        if metadata.get("status") != "complete":
            return
        if not data_path.exists():
            return

        with data_path.open("r", encoding="utf-8") as handle:
            visualization_data = json.load(handle)
        if visualization_data.get("schema") != "alice.experiment_pareto_onion.v1":
            return

        html_path = analysis_dir / self.html_filename
        interactive_data = compact_pareto_onion_interactive_data(
            visualization_data,
            max_nodes=self.max_interactive_nodes,
            max_nodes_per_layer=self.max_nodes_per_layer,
            seed=self.compaction_seed,
        )
        save_interactive_pareto_onion_html(
            html_path,
            interactive_data,
            title=f"{experiment_dir.name}: interactive experiment Pareto onion",
        )

        metadata["interactive_output"] = str(html_path.relative_to(experiment_dir))
        metadata["interactive_compaction"] = interactive_data["compaction"]
        metadata["interaction"] = (
            "Click a node to highlight directed dominance chains upward to "
            "dominating layers and downward to dominated layers; click the "
            "background or Reset to show the full onion again."
        )
        write_metadata(metadata_path, metadata)


def objective_best_by_step(
    steps: list[dict[str, Any]],
    problem: Any,
    objective_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    evaluations = []
    current_best = []
    objectives_minimize = objective_directions(problem, objective_count)

    for step in steps:
        objective_values = []
        for solution in step.get("current_solutions") or []:
            values = objective_vector(problem, solution, objective_count)
            if values is not None:
                objective_values.append(values)
        if not objective_values:
            continue

        matrix = np.vstack(objective_values)
        evaluations.append(int(step["evaluation_count"]))
        current_best.append(best_row_values(matrix, objectives_minimize))

    return np.array(evaluations, dtype=int), np.vstack(current_best)


def load_sampled_objectives(
    run_dir: Path,
    problem: Any,
    objective_count: int,
) -> tuple[np.ndarray, str]:
    result_path = run_dir / "result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        metadata = result.get("metadata") or {}
        for key in ("samples", "archive"):
            rows = objective_rows_from_metadata(metadata.get(key), objective_count)
            if rows:
                return np.vstack(rows), f"result.json metadata.{key}"

    steps = load_trace_steps(run_dir / "trace.jsonl")
    rows = []
    for step in steps:
        for solution in step.get("current_solutions") or []:
            values = objective_vector(problem, solution, objective_count)
            if values is not None:
                rows.append(values)
    if rows:
        return np.vstack(rows), "trace.jsonl current_solutions"
    return np.empty((0, objective_count), dtype=float), "none"


def objective_rows_from_metadata(
    entries: Any,
    objective_count: int,
) -> list[np.ndarray]:
    rows = []
    if not isinstance(entries, list):
        return rows
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        values = entry.get("objectives")
        try:
            row = np.asarray(values, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            continue
        if row.size == objective_count and np.all(np.isfinite(row)):
            rows.append(row)
    return rows


def load_sampled_solution_objectives(
    run_dir: Path,
    problem: Any,
    objective_count: int,
) -> tuple[list[dict[str, Any]], str]:
    result_path = run_dir / "result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        metadata = result.get("metadata") or {}
        for key in ("samples", "archive"):
            samples = solution_objective_samples_from_metadata(
                metadata.get(key),
                objective_count,
            )
            if samples:
                return samples, f"result.json metadata.{key}"

    steps = load_trace_steps(run_dir / "trace.jsonl")
    samples = []
    for step in steps:
        for solution in step.get("current_solutions") or []:
            solution_vector = numeric_vector(solution)
            objectives = objective_vector(problem, solution, objective_count)
            if solution_vector is not None and objectives is not None:
                samples.append(
                    {
                        "solution": solution,
                        "solution_vector": solution_vector,
                        "objectives": objectives,
                    }
                )
    if samples:
        return samples, "trace.jsonl current_solutions"
    return [], "none"


def solution_objective_samples_from_metadata(
    entries: Any,
    objective_count: int,
) -> list[dict[str, Any]]:
    samples = []
    if not isinstance(entries, list):
        return samples
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        solution = entry.get("solution")
        solution_vector = numeric_vector(solution)
        try:
            objectives = np.asarray(entry.get("objectives"), dtype=float).reshape(-1)
        except (TypeError, ValueError):
            continue
        if (
            solution_vector is not None
            and objectives.size == objective_count
            and np.all(np.isfinite(objectives))
        ):
            samples.append(
                {
                    "solution": solution,
                    "solution_vector": solution_vector,
                    "objectives": objectives,
                }
            )
    return samples


def objective_vector(
    problem: Any,
    solution: Any,
    objective_count: int,
) -> np.ndarray | None:
    try:
        values = np.asarray(problem.evaluate(solution), dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if values.size != objective_count or not np.all(np.isfinite(values)):
        return None
    return values


def objective_directions(problem: Any, objective_count: int) -> list[bool]:
    directions = list(getattr(problem, "objectives_minimize", []))
    if not directions:
        directions = [bool(getattr(problem, "minimize", True))] * objective_count
    if len(directions) != objective_count:
        raise ValueError("objectives_minimize must match objective_count.")
    return [bool(direction) for direction in directions]


def objective_labels(problem: Any, objective_count: int) -> list[str]:
    names = list(getattr(problem, "objective_names", []))
    if len(names) != objective_count:
        names = [f"f{index + 1}" for index in range(objective_count)]
    return [str(name) for name in names]


def best_row_values(
    values: np.ndarray,
    objectives_minimize: list[bool],
) -> np.ndarray:
    best_values = []
    for objective_index, minimize in enumerate(objectives_minimize):
        column = values[:, objective_index]
        best_values.append(np.min(column) if minimize else np.max(column))
    return np.array(best_values, dtype=float)


def best_so_far_by_objective(
    values: np.ndarray,
    objectives_minimize: list[bool],
) -> np.ndarray:
    best_values = values[0].copy()
    rows = []
    for row in values:
        for objective_index, minimize in enumerate(objectives_minimize):
            if minimize:
                best_values[objective_index] = min(
                    best_values[objective_index],
                    row[objective_index],
                )
            else:
                best_values[objective_index] = max(
                    best_values[objective_index],
                    row[objective_index],
                )
        rows.append(best_values.copy())
    return np.vstack(rows)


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


def pareto_onion_layers(
    values: np.ndarray,
    objectives_minimize: list[bool],
) -> np.ndarray:
    layers = np.full(values.shape[0], -1, dtype=int)
    remaining = np.arange(values.shape[0])
    layer = 0
    while remaining.size > 0:
        front_mask = pareto_front_mask(values[remaining], objectives_minimize)
        front_indices = remaining[front_mask]
        layers[front_indices] = layer
        remaining = remaining[~front_mask]
        layer += 1
    return layers


def pareto_onion_edges(
    values: np.ndarray,
    layers: np.ndarray,
    objectives_minimize: list[bool],
) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for target_index, layer in enumerate(layers):
        if layer <= 0:
            continue
        candidate_indices = np.flatnonzero(layers == layer - 1)
        dominators = [
            int(source_index)
            for source_index in candidate_indices
            if dominates_objectives(
                values[source_index],
                values[target_index],
                objectives_minimize,
            )
        ]
        if not dominators:
            earlier_indices = np.flatnonzero((layers >= 0) & (layers < layer))
            dominators = [
                int(source_index)
                for source_index in earlier_indices
                if dominates_objectives(
                    values[source_index],
                    values[target_index],
                    objectives_minimize,
                )
            ]
        edges.extend((source_index, int(target_index)) for source_index in dominators)
    return edges


def classify_edge_scopes(
    edges: list[tuple[int, int]],
    run_indices: np.ndarray,
) -> list[str]:
    return [
        "within_run" if run_indices[source] == run_indices[target] else "cross_run"
        for source, target in edges
    ]


def dominates_objectives(
    first: np.ndarray,
    second: np.ndarray,
    objectives_minimize: list[bool],
) -> bool:
    first_comparable = comparable_objective_values(first, objectives_minimize)
    second_comparable = comparable_objective_values(second, objectives_minimize)
    return bool(
        np.all(first_comparable <= second_comparable)
        and np.any(first_comparable < second_comparable)
    )


def comparable_objective_values(
    values: np.ndarray,
    objectives_minimize: list[bool],
) -> np.ndarray:
    signs = np.array([1.0 if minimize else -1.0 for minimize in objectives_minimize])
    return values * signs


def project_one_dimensional_pca(
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    center = np.mean(matrix, axis=0)
    centered = matrix - center
    if matrix.shape[0] < 2 or np.allclose(centered, 0.0):
        component = np.zeros(matrix.shape[1], dtype=float)
        if matrix.shape[1] > 0:
            component[0] = 1.0
        projection = np.sum(centered * component, axis=1)
        return projection, component, center, 0.0

    _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
    component = vh[0]
    projection = np.sum(centered * component, axis=1)
    if not np.all(np.isfinite(projection)):
        projection = np.zeros(matrix.shape[0], dtype=float)
        component = np.zeros(matrix.shape[1], dtype=float)
        if matrix.shape[1] > 0:
            component[0] = 1.0
        return projection, component, center, 0.0
    denominator = max(matrix.shape[0] - 1, 1)
    variance = float((singular_values[0] ** 2) / denominator)
    return projection, component, center, variance


def pareto_onion_visualization_data(
    samples: list[dict[str, Any]],
    pca_coordinates: np.ndarray,
    layers: np.ndarray,
    edges: list[tuple[int, int]],
    objective_names: list[str],
    objectives_minimize: list[bool],
    pca_component: np.ndarray,
    pca_center: np.ndarray,
    explained_variance: float,
    sample_source: str,
) -> JsonDict:
    layer_count = int(np.max(layers)) + 1
    return {
        "schema": "alice.pareto_onion.v1",
        "sample_source": sample_source,
        "objective_names": objective_names,
        "objectives_minimize": objectives_minimize,
        "pca": {
            "dimension": 1,
            "center": pca_center.tolist(),
            "component": pca_component.tolist(),
            "explained_variance": float(explained_variance),
        },
        "layers": [
            {
                "layer": layer,
                "label": f"Layer {layer}",
                "sample_ids": [
                    int(index)
                    for index in np.flatnonzero(layers == layer)
                ],
            }
            for layer in range(layer_count)
        ],
        "nodes": [
            {
                "id": index,
                "layer": int(layers[index]),
                "pca1": float(pca_coordinates[index]),
                "solution": samples[index]["solution"],
                "objectives": samples[index]["objectives"].tolist(),
            }
            for index in range(len(samples))
        ],
        "edges": [
            {
                "source": int(source),
                "target": int(target),
                "relation": "dominates",
            }
            for source, target in edges
        ],
    }


def experiment_pareto_onion_visualization_data(
    samples: list[dict[str, Any]],
    run_samples: list[dict[str, Any]],
    pca_coordinates: np.ndarray,
    layers: np.ndarray,
    edges: list[tuple[int, int]],
    edge_scopes: list[str],
    objective_names: list[str],
    objectives_minimize: list[bool],
    pca_component: np.ndarray,
    pca_center: np.ndarray,
    explained_variance: float,
) -> JsonDict:
    layer_count = int(np.max(layers)) + 1
    return {
        "schema": "alice.experiment_pareto_onion.v1",
        "objective_names": objective_names,
        "objectives_minimize": objectives_minimize,
        "runs": [
            {
                "run_index": int(item["run_index"]),
                "run_label": str(item["run_label"]),
                "sample_source": str(item["sample_source"]),
                "samples": len(item["samples"]),
            }
            for item in run_samples
        ],
        "pca": {
            "dimension": 1,
            "center": pca_center.tolist(),
            "component": pca_component.tolist(),
            "explained_variance": float(explained_variance),
        },
        "layers": [
            {
                "layer": layer,
                "label": f"Layer {layer}",
                "sample_ids": [
                    int(index)
                    for index in np.flatnonzero(layers == layer)
                ],
            }
            for layer in range(layer_count)
        ],
        "nodes": [
            {
                "id": index,
                "run_index": int(samples[index]["run_index"]),
                "run_label": str(samples[index]["run_label"]),
                "run_sample_source": str(samples[index]["run_sample_source"]),
                "layer": int(layers[index]),
                "pca1": float(pca_coordinates[index]),
                "solution": samples[index]["solution"],
                "objectives": samples[index]["objectives"].tolist(),
            }
            for index in range(len(samples))
        ],
        "edges": [
            {
                "source": int(source),
                "target": int(target),
                "relation": "dominates",
                "scope": edge_scopes[index],
                "source_run": str(samples[source]["run_label"]),
                "target_run": str(samples[target]["run_label"]),
            }
            for index, (source, target) in enumerate(edges)
        ],
    }


def compact_pareto_onion_interactive_data(
    visualization_data: JsonDict,
    max_nodes: int,
    max_nodes_per_layer: int,
    seed: int,
) -> JsonDict:
    nodes = list(visualization_data.get("nodes") or [])
    selected_ids = select_interactive_node_ids(
        nodes,
        max_nodes=max_nodes,
        max_nodes_per_layer=max_nodes_per_layer,
        seed=seed,
    )
    node_by_id = {int(node["id"]): node for node in nodes}
    selected_nodes = [node_by_id[node_id] for node_id in selected_ids]
    layer_counts = layer_counts_from_nodes(selected_nodes)

    run_labels: list[str] = []
    run_label_to_index: dict[str, int] = {}
    compact_nodes = []
    for node in selected_nodes:
        run_index = None
        run_label = node.get("run_label")
        if run_label is not None:
            run_label = str(run_label)
            if run_label not in run_label_to_index:
                run_label_to_index[run_label] = len(run_labels)
                run_labels.append(run_label)
            run_index = run_label_to_index[run_label]
        compact_nodes.append(
            [
                int(node["id"]),
                int(node["layer"]),
                round_float(float(node["pca1"])),
                run_index,
            ]
        )

    compact_objectives = [
        [round_float(float(value)) for value in node["objectives"]]
        for node in selected_nodes
    ]
    source_schema = str(visualization_data.get("schema", "unknown"))
    original_count = len(nodes)
    selected_count = len(selected_nodes)
    mode = "full" if selected_count == original_count else "deterministic_sample"
    omitted = ["solutions", "edge_objects", "layer_sample_ids"]
    if mode == "deterministic_sample":
        omitted.append("unselected_nodes")

    return {
        "schema": "alice.pareto_onion_interactive.v2",
        "source_schema": source_schema,
        "objective_names": visualization_data.get("objective_names", []),
        "objectives_minimize": visualization_data.get("objectives_minimize", []),
        "pca": visualization_data.get("pca", {}),
        "runs": run_labels,
        "layers": [
            {
                "layer": layer,
                "label": f"Layer {layer}",
                "count": count,
            }
            for layer, count in layer_counts
        ],
        "nodes": compact_nodes,
        "objectives": compact_objectives,
        "compaction": {
            "mode": mode,
            "seed": int(seed),
            "original_nodes": original_count,
            "interactive_nodes": selected_count,
            "max_nodes": int(max_nodes),
            "max_nodes_per_layer": int(max_nodes_per_layer),
            "float_precision": "6 significant digits",
            "dominance_edges": "computed in browser on node click",
            "omitted": omitted,
            "limitations": [
                (
                    "The full analyzer data file remains the audit artifact; "
                    "the interactive HTML is optimized for browser rendering."
                ),
                (
                    "When sampled, selected nodes preserve layer coverage, "
                    "objective extremes, PCA extremes, and deterministic "
                    "within-layer representatives."
                ),
            ],
        },
    }


def select_interactive_node_ids(
    nodes: list[dict[str, Any]],
    max_nodes: int,
    max_nodes_per_layer: int,
    seed: int,
) -> list[int]:
    if not nodes:
        return []
    if max_nodes <= 0:
        raise ValueError("max_nodes must be positive.")
    if max_nodes_per_layer <= 0:
        raise ValueError("max_nodes_per_layer must be positive.")
    if len(nodes) <= max_nodes and all_layer_sizes_within_limit(
        nodes,
        max_nodes_per_layer,
    ):
        return [int(node["id"]) for node in nodes]

    rng = np.random.default_rng(seed)
    by_layer: dict[int, list[dict[str, Any]]] = {}
    for node in nodes:
        by_layer.setdefault(int(node["layer"]), []).append(node)

    layer_order = sorted(by_layer)
    quotas = interactive_layer_quotas(
        {layer: len(layer_nodes) for layer, layer_nodes in by_layer.items()},
        max_nodes=max_nodes,
        max_nodes_per_layer=max_nodes_per_layer,
    )
    selected: set[int] = set()
    for layer in layer_order:
        layer_nodes = by_layer[layer]
        quota = quotas[layer]
        for node_id in layer_extreme_node_ids(layer_nodes):
            if len(selected) >= max_nodes:
                break
            if layer_selected_count(layer_nodes, selected) < quota:
                selected.add(node_id)
        remaining = quota - layer_selected_count(layer_nodes, selected)
        if remaining <= 0:
            continue
        candidates = [
            node for node in layer_nodes if int(node["id"]) not in selected
        ]
        for node_id in representative_layer_node_ids(candidates, remaining, rng):
            if len(selected) >= max_nodes:
                break
            selected.add(node_id)

    return [
        int(node["id"])
        for node in nodes
        if int(node["id"]) in selected
    ]


def all_layer_sizes_within_limit(
    nodes: list[dict[str, Any]],
    max_nodes_per_layer: int,
) -> bool:
    counts: dict[int, int] = {}
    for node in nodes:
        layer = int(node["layer"])
        counts[layer] = counts.get(layer, 0) + 1
    return all(count <= max_nodes_per_layer for count in counts.values())


def interactive_layer_quotas(
    layer_sizes: dict[int, int],
    max_nodes: int,
    max_nodes_per_layer: int,
) -> dict[int, int]:
    layers = sorted(layer_sizes)
    minimum_quota = 1 if max_nodes >= len(layers) else 0
    weights = {
        layer: math.sqrt(size)
        for layer, size in layer_sizes.items()
    }
    weight_total = sum(weights.values()) or 1.0
    quotas = {
        layer: min(
            layer_sizes[layer],
            max_nodes_per_layer,
            max(
                minimum_quota,
                int(math.floor(max_nodes * weights[layer] / weight_total)),
            ),
        )
        for layer in layers
    }
    while sum(quotas.values()) < min(max_nodes, sum(layer_sizes.values())):
        candidates = [
            layer
            for layer in layers
            if quotas[layer] < min(layer_sizes[layer], max_nodes_per_layer)
        ]
        if not candidates:
            break
        layer = max(candidates, key=lambda item: layer_sizes[item] - quotas[item])
        quotas[layer] += 1
    while sum(quotas.values()) > max_nodes:
        candidates = [layer for layer in layers if quotas[layer] > 1]
        if not candidates:
            break
        layer = max(candidates, key=lambda item: quotas[item])
        quotas[layer] -= 1
    return quotas


def layer_extreme_node_ids(layer_nodes: list[dict[str, Any]]) -> list[int]:
    if not layer_nodes:
        return []
    ids: list[int] = []

    def add_extreme(values: list[float]) -> None:
        minimum_index = int(np.argmin(values))
        maximum_index = int(np.argmax(values))
        ids.append(int(layer_nodes[minimum_index]["id"]))
        ids.append(int(layer_nodes[maximum_index]["id"]))

    add_extreme([float(node["pca1"]) for node in layer_nodes])
    objective_count = len(layer_nodes[0].get("objectives") or [])
    for objective_index in range(objective_count):
        add_extreme([
            float(node["objectives"][objective_index])
            for node in layer_nodes
        ])
    return list(dict.fromkeys(ids))


def layer_selected_count(
    layer_nodes: list[dict[str, Any]],
    selected: set[int],
) -> int:
    return sum(1 for node in layer_nodes if int(node["id"]) in selected)


def representative_layer_node_ids(
    layer_nodes: list[dict[str, Any]],
    count: int,
    rng: np.random.Generator,
) -> list[int]:
    if count <= 0 or not layer_nodes:
        return []
    ordered = sorted(
        layer_nodes,
        key=lambda node: (float(node["pca1"]), int(node["id"])),
    )
    if len(ordered) <= count:
        return [int(node["id"]) for node in ordered]
    positions = np.linspace(0, len(ordered) - 1, num=count)
    chosen_indices = list(dict.fromkeys(int(round(position)) for position in positions))
    while len(chosen_indices) < count:
        candidate = int(rng.integers(0, len(ordered)))
        if candidate not in chosen_indices:
            chosen_indices.append(candidate)
    chosen_indices.sort()
    return [int(ordered[index]["id"]) for index in chosen_indices]


def layer_counts_from_nodes(nodes: list[dict[str, Any]]) -> list[tuple[int, int]]:
    counts: dict[int, int] = {}
    for node in nodes:
        layer = int(node["layer"])
        counts[layer] = counts.get(layer, 0) + 1
    return sorted(counts.items())


def round_float(value: float) -> float:
    return float(f"{value:.6g}")


def save_interactive_pareto_onion_html(
    output_path: Path,
    visualization_data: JsonDict,
    title: str,
) -> None:
    payload = json.dumps(visualization_data, sort_keys=True).replace("</", "<\\/")
    escaped_title = html.escape(title)
    document = INTERACTIVE_PARETO_ONION_HTML.replace(
        "__TITLE__", escaped_title
    ).replace("__DATA__", payload)
    output_path.write_text(document, encoding="utf-8")


INTERACTIVE_PARETO_ONION_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --ink: #1f2933;
  --muted: #697386;
  --line: #d5dce8;
  --panel: #ffffff;
  --page: #f5f7fb;
  --accent: #0f766e;
  --selected: #c2410c;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--page);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
main {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 280px;
  min-height: 100vh;
}
#plot-frame {
  width: 100%;
  height: 100vh;
  overflow: auto;
  background: var(--panel);
}
#plot-surface {
  position: relative;
}
#plot {
  position: absolute;
  inset: 0;
  display: block;
  max-width: none;
}
aside {
  border-left: 1px solid var(--line);
  background: #fbfcfe;
  padding: 16px;
  overflow: auto;
}
h1 {
  margin: 0 0 10px;
  font-size: 18px;
  font-weight: 650;
}
button {
  width: 100%;
  min-height: 34px;
  border: 1px solid #b8c2d6;
  border-radius: 6px;
  background: #ffffff;
  color: var(--ink);
  font: inherit;
  cursor: pointer;
}
button:hover { border-color: var(--accent); }
.control {
  display: grid;
  gap: 6px;
  margin: 12px 0;
  color: var(--muted);
  font-size: 13px;
}
.control-header {
  display: flex;
  justify-content: space-between;
  gap: 12px;
}
.control strong { color: var(--ink); font-weight: 650; }
input[type="range"] {
  width: 100%;
  accent-color: var(--accent);
}
.metric {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 8px;
  margin: 7px 0;
  color: var(--muted);
  font-size: 13px;
}
.metric strong { color: var(--ink); font-weight: 650; }
#details {
  margin-top: 16px;
  font-size: 13px;
  line-height: 1.45;
}
#details code {
  display: block;
  margin-top: 6px;
  padding: 8px;
  overflow-wrap: anywhere;
  white-space: pre-wrap;
  background: #eef2f7;
  border-radius: 6px;
  color: #243447;
}
.edge {
  stroke: #9aa6b8;
  stroke-width: 0.8;
  opacity: 0.25;
  vector-effect: non-scaling-stroke;
}
.edge.active {
  stroke: var(--selected);
  stroke-width: 1.7;
  opacity: 0.82;
}
.edge.dim { opacity: 0.04; }
.node {
  stroke: #17212b;
  stroke-width: 0.55;
  cursor: pointer;
  opacity: 0.92;
  vector-effect: non-scaling-stroke;
}
.node:hover { stroke-width: 1.4; }
.node.active {
  stroke: #111827;
  stroke-width: 1.8;
  opacity: 1;
}
.node.selected {
  stroke: var(--selected);
  stroke-width: 2.8;
}
.node.dim { opacity: 0.14; }
.layer-line {
  stroke: #d8dee9;
  stroke-width: 1.1;
  vector-effect: non-scaling-stroke;
}
.axis-label, .layer-label {
  fill: var(--muted);
  font-size: 12px;
}
@media (max-width: 760px) {
  main { grid-template-columns: 1fr; }
  #plot-frame { height: 68vh; }
  aside {
    border-left: 0;
    border-top: 1px solid var(--line);
  }
}
</style>
</head>
<body>
<main>
  <div id="plot-frame">
    <div id="plot-surface">
      <svg id="plot" role="img" aria-label="Interactive Pareto onion plot"></svg>
    </div>
  </div>
  <aside>
    <h1>__TITLE__</h1>
    <button id="reset" type="button">Reset</button>
    <label class="control" for="zoom">
      <span class="control-header">
        <span>Zoom</span>
        <strong id="zoom-value">1.0x</strong>
      </span>
      <input id="zoom" type="range" min="1" max="8" step="0.25" value="1">
    </label>
    <div class="metric"><span>Samples</span><strong id="sample-count"></strong></div>
    <div class="metric"><span>Layers</span><strong id="layer-count"></strong></div>
    <div class="metric"><span>Edges</span><strong id="edge-count"></strong></div>
    <div class="metric"><span>Highlighted</span><strong id="highlight-count">all</strong></div>
    <div id="details">Click a node to inspect its directed dominance chains.</div>
  </aside>
</main>
<script>
const data = __DATA__;
const plotFrame = document.getElementById("plot-frame");
const plotSurface = document.getElementById("plot-surface");
const svg = document.getElementById("plot");
const resetButton = document.getElementById("reset");
const zoomControl = document.getElementById("zoom");
const zoomValue = document.getElementById("zoom-value");
const layerColors = [
  "#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2",
  "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ab"
];
const rawNodes = data.nodes || [];
const objectives = data.objectives || [];
const runs = data.runs || [];
const nodes = rawNodes.map((row, index) => ({
  id: row[0],
  layer: row[1],
  pca1: row[2],
  runIndex: row[3],
  objectives: objectives[index] || []
}));
const layers = data.layers || [];
const nodeById = new Map(nodes.map((node) => [node.id, node]));
const nodeIndexById = new Map(nodes.map((node, index) => [node.id, index]));
const incomingOnionEdgeCache = new Map();
const comparableObjectives = nodes.map((node) =>
  node.objectives.map((value, index) =>
    (data.objectives_minimize || [])[index] ? value : -value
  )
);
let activeNodeId = null;
let zoomFactor = Number(zoomControl.value);
document.getElementById("sample-count").textContent = nodes.length;
document.getElementById("layer-count").textContent = layers.length;
document.getElementById("edge-count").textContent = "on click";

function paddedExtent(values) {
  if (values.length === 0) return [-1, 1];
  let min = Math.min(...values);
  let max = Math.max(...values);
  if (min === max) {
    min -= 0.5;
    max += 0.5;
  }
  const pad = (max - min) * 0.06;
  return [min - pad, max + pad];
}

function scale(value, inMin, inMax, outMin, outMax) {
  return outMin + ((value - inMin) / (inMax - inMin)) * (outMax - outMin);
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function setZoom(value) {
  zoomFactor = clamp(Number(value) || 1, 1, 8);
  zoomControl.value = String(zoomFactor);
  zoomValue.textContent = `${zoomFactor.toFixed(2).replace(/\\.00$/, ".0")}x`;
}

function edgeKey(edge) {
  return `${edge.source}->${edge.target}`;
}

function dominates(sourceIndex, targetIndex) {
  const source = comparableObjectives[sourceIndex];
  const target = comparableObjectives[targetIndex];
  if (!source || !target || source.length !== target.length) return false;
  let strictlyBetter = false;
  for (let index = 0; index < source.length; index += 1) {
    if (source[index] > target[index]) return false;
    if (source[index] < target[index]) strictlyBetter = true;
  }
  return strictlyBetter;
}

function incomingOnionEdges(targetId) {
  if (incomingOnionEdgeCache.has(targetId)) {
    return incomingOnionEdgeCache.get(targetId);
  }
  const target = nodeById.get(targetId);
  const targetIndex = nodeIndexById.get(targetId);
  if (!target || targetIndex === undefined || target.layer <= 0) {
    incomingOnionEdgeCache.set(targetId, []);
    return [];
  }
  const edges = [];
  const previousLayer = [];
  const earlierLayers = [];
  for (let index = 0; index < nodes.length; index += 1) {
    const candidate = nodes[index];
    if (candidate.id === targetId || candidate.layer >= target.layer) continue;
    if (dominates(index, targetIndex)) {
      if (candidate.layer === target.layer - 1) {
        previousLayer.push({ source: candidate.id, target: targetId });
      } else {
        earlierLayers.push({ source: candidate.id, target: targetId });
      }
    }
  }
  const result = previousLayer.length > 0 ? previousLayer : earlierLayers;
  incomingOnionEdgeCache.set(targetId, result);
  return result;
}

function neighboringDominanceEdges(currentId, direction) {
  if (direction === "incoming") {
    return incomingOnionEdges(currentId);
  }
  const edges = [];
  for (const target of nodes) {
    if (target.id === currentId) continue;
    for (const edge of incomingOnionEdges(target.id)) {
      if (edge.source === currentId) edges.push(edge);
    }
  }
  return edges;
}

function traceDominanceChains(startId) {
  const tracedNodes = new Set([startId]);
  const tracedEdges = new Set();
  const upstream = [startId];
  const downstream = [startId];
  const seenUpstream = new Set([startId]);
  const seenDownstream = new Set([startId]);
  while (upstream.length > 0) {
    const current = upstream.shift();
    for (const edge of neighboringDominanceEdges(current, "incoming")) {
      tracedEdges.add(edgeKey(edge));
      tracedNodes.add(edge.source);
      if (!seenUpstream.has(edge.source)) {
        seenUpstream.add(edge.source);
        upstream.push(edge.source);
      }
    }
  }
  while (downstream.length > 0) {
    const current = downstream.shift();
    for (const edge of neighboringDominanceEdges(current, "outgoing")) {
      tracedEdges.add(edgeKey(edge));
      tracedNodes.add(edge.target);
      if (!seenDownstream.has(edge.target)) {
        seenDownstream.add(edge.target);
        downstream.push(edge.target);
      }
    }
  }
  return { nodes: tracedNodes, edges: tracedEdges };
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function summarizeNode(node, trace) {
  const objectiveLines = (data.objective_names || []).map((name, index) => {
    const direction = data.objectives_minimize[index] ? "min" : "max";
    return `${name} (${direction}): ${node.objectives[index]}`;
  });
  const runLine = node.runIndex === null ? "" : `<br>Run: ${escapeHtml(runs[node.runIndex])}`;
  const compactionLine = data.compaction && data.compaction.mode !== "full"
    ? `<br>Interactive subset: ${escapeHtml(data.compaction.interactive_nodes)} of ${escapeHtml(data.compaction.original_nodes)} nodes`
    : "";
  document.getElementById("highlight-count").textContent =
    `${trace.nodes.size} nodes, ${trace.edges.size} edges`;
  document.getElementById("details").innerHTML = `
    <strong>Node ${escapeHtml(node.id)}</strong><br>
    Layer ${escapeHtml(node.layer)}<br>
    PCA 1: ${escapeHtml(Number(node.pca1).toPrecision(6))}${runLine}${compactionLine}
    <code>${escapeHtml(objectiveLines.join("\\n"))}</code>
  `;
}

function render(activeId = null) {
  const width = 1100;
  const height = Math.max(360, 130 + layers.length * 56);
  const margin = { top: 42, right: 42, bottom: 52, left: 132 };
  svg.innerHTML = "";
  const xValues = nodes.map((node) => node.pca1);
  const [xMin, xMax] = paddedExtent(xValues);
  const x = (value) => scale(value, xMin, xMax, margin.left, width - margin.right);
  const y = (layer) => scale(layer, 0, Math.max(layers.length - 1, 1), margin.top, height - margin.bottom);
  const trace = activeId === null ? null : traceDominanceChains(activeId);
  const renderedWidth = width * zoomFactor;
  const renderedHeight = height * zoomFactor;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  plotSurface.style.width = `${renderedWidth}px`;
  plotSurface.style.height = `${renderedHeight}px`;
  svg.setAttribute("width", String(renderedWidth));
  svg.setAttribute("height", String(renderedHeight));
  svg.style.width = `${renderedWidth}px`;
  svg.style.height = `${renderedHeight}px`;

  for (const layer of layers) {
    const yPosition = y(layer.layer);
    svg.insertAdjacentHTML("beforeend",
      `<line class="layer-line" x1="${margin.left}" x2="${width - margin.right}" y1="${yPosition}" y2="${yPosition}"></line>`
    );
    const count = layer.count === undefined ? 0 : layer.count;
    svg.insertAdjacentHTML("beforeend",
      `<text class="layer-label" x="16" y="${yPosition + 4}">Layer ${layer.layer} (n=${count})</text>`
    );
  }

  if (trace) {
    for (const key of trace.edges) {
      const [sourceId, targetId] = key.split("->").map((value) => Number(value));
      const source = nodeById.get(sourceId);
      const target = nodeById.get(targetId);
      if (!source || !target) continue;
      svg.insertAdjacentHTML("beforeend",
        `<line class="edge active" x1="${x(source.pca1)}" y1="${y(source.layer)}" x2="${x(target.pca1)}" y2="${y(target.layer)}"></line>`
      );
    }
  }

  for (const node of nodes) {
    const isSelected = node.id === activeId;
    const isActive = trace ? trace.nodes.has(node.id) : false;
    const nodeClass = trace
      ? `node ${isSelected ? "selected" : isActive ? "active" : "dim"}`
      : "node";
    const radius = isSelected ? 6.4 : isActive ? 5.4 : 4.4;
    const fill = layerColors[node.layer % layerColors.length];
    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("class", nodeClass);
    circle.setAttribute("cx", x(node.pca1));
    circle.setAttribute("cy", y(node.layer));
    circle.setAttribute("r", radius);
    circle.setAttribute("fill", fill);
    circle.addEventListener("click", (event) => {
      event.stopPropagation();
      activeNodeId = node.id;
      const nextTrace = traceDominanceChains(node.id);
      summarizeNode(node, nextTrace);
      render(activeNodeId);
    });
    circle.insertAdjacentHTML("beforeend", `<title>Node ${node.id}, layer ${node.layer}</title>`);
    svg.appendChild(circle);
  }

  svg.insertAdjacentHTML("beforeend",
    `<text class="axis-label" x="${width / 2}" y="${height - 16}" text-anchor="middle">PCA 1</text>`
  );
  centerScrollOnNode(activeId, x, y, width, height);
}

function centerScrollOnNode(activeId, x, y, width, height) {
  if (activeId === null || zoomFactor <= 1) return;
  const activeNode = nodeById.get(activeId);
  if (!activeNode) return;
  const renderedWidth = plotSurface.offsetWidth || svg.clientWidth || plotFrame.clientWidth;
  const renderedHeight = plotSurface.offsetHeight || svg.clientHeight || plotFrame.clientHeight;
  const renderedX = (x(activeNode.pca1) / width) * renderedWidth;
  const renderedY = (y(activeNode.layer) / height) * renderedHeight;
  plotFrame.scrollLeft = clamp(
    renderedX - plotFrame.clientWidth / 2,
    0,
    Math.max(0, renderedWidth - plotFrame.clientWidth)
  );
  plotFrame.scrollTop = clamp(
    renderedY - plotFrame.clientHeight / 2,
    0,
    Math.max(0, renderedHeight - plotFrame.clientHeight)
  );
}

function reset() {
  activeNodeId = null;
  setZoom(1);
  plotFrame.scrollLeft = 0;
  plotFrame.scrollTop = 0;
  document.getElementById("highlight-count").textContent = "all";
  document.getElementById("details").textContent =
    "Click a node to inspect its directed dominance chains.";
  render(null);
}

svg.addEventListener("click", reset);
resetButton.addEventListener("click", reset);
zoomControl.addEventListener("input", () => {
  const previousWidth = Math.max(plotSurface.offsetWidth, 1);
  const previousHeight = Math.max(plotSurface.offsetHeight, 1);
  const centerX = (plotFrame.scrollLeft + plotFrame.clientWidth / 2) / previousWidth;
  const centerY = (plotFrame.scrollTop + plotFrame.clientHeight / 2) / previousHeight;
  setZoom(zoomControl.value);
  render(activeNodeId);
  if (activeNodeId === null) {
    plotFrame.scrollLeft = clamp(
      centerX * plotSurface.offsetWidth - plotFrame.clientWidth / 2,
      0,
      Math.max(0, plotSurface.offsetWidth - plotFrame.clientWidth)
    );
    plotFrame.scrollTop = clamp(
      centerY * plotSurface.offsetHeight - plotFrame.clientHeight / 2,
      0,
      Math.max(0, plotSurface.offsetHeight - plotFrame.clientHeight)
    );
  }
});
setZoom(1);
render(null);
</script>
</body>
</html>
"""


def save_pairwise_pareto_plot(
    output_path: Path,
    objective_matrix: np.ndarray,
    global_front_mask: np.ndarray,
    objective_names: list[str],
    objectives_minimize: list[bool],
    title: str,
    point_size: float,
    dpi: int,
) -> list[JsonDict]:
    pairs = list(combinations(range(objective_matrix.shape[1]), 2))
    columns = min(3, len(pairs))
    rows = int(math.ceil(len(pairs) / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5.0 * columns, 4.2 * rows),
        squeeze=False,
    )
    pair_metadata: list[JsonDict] = []

    for axis in axes.ravel()[len(pairs) :]:
        axis.axis("off")

    for axis, pair in zip(axes.ravel(), pairs):
        pair_values = objective_matrix[:, pair]
        pair_directions = [objectives_minimize[index] for index in pair]
        pair_front_mask = pareto_front_mask(pair_values, pair_directions)
        overlap_mask = pair_front_mask & global_front_mask
        pairwise_only_mask = pair_front_mask & ~global_front_mask
        global_only_mask = global_front_mask & ~pair_front_mask
        sample_count = int(objective_matrix.shape[0])
        pair_front_count = int(np.count_nonzero(pair_front_mask))
        global_front_count = int(np.count_nonzero(global_front_mask))
        overlap_count = int(np.count_nonzero(overlap_mask))

        axis.scatter(
            pair_values[:, 0],
            pair_values[:, 1],
            s=point_size,
            color="0.72",
            alpha=0.45,
            linewidth=0,
            label=f"sampled (n={sample_count})",
        )
        axis.scatter(
            pair_values[global_front_mask, 0],
            pair_values[global_front_mask, 1],
            s=point_size * 1.65,
            color="tab:orange",
            marker="D",
            edgecolors="black",
            linewidth=0.25,
            alpha=0.78,
            label=f"global front (n={global_front_count})",
        )
        axis.scatter(
            pair_values[pairwise_only_mask, 0],
            pair_values[pairwise_only_mask, 1],
            s=point_size * 1.8,
            facecolors="none",
            edgecolors="tab:blue",
            linewidth=0.9,
            label=f"pairwise only (n={int(np.count_nonzero(pairwise_only_mask))})",
        )
        axis.scatter(
            pair_values[overlap_mask, 0],
            pair_values[overlap_mask, 1],
            s=point_size * 2.2,
            color="tab:green",
            marker="*",
            edgecolors="black",
            linewidth=0.4,
            label=f"pairwise + global (n={overlap_count})",
        )

        first, second = pair
        axis.set_xlabel(objective_axis_label(objective_names, objectives_minimize, first))
        axis.set_ylabel(objective_axis_label(objective_names, objectives_minimize, second))
        axis.set_title(
            f"{objective_names[first]} vs {objective_names[second]}\n"
            f"pairwise={pair_front_count}, global={global_front_count}, "
            f"global-only={int(np.count_nonzero(global_only_mask))}"
        )
        axis.grid(True, alpha=0.22)
        axis.legend(loc="best", fontsize="small")
        pair_metadata.append(
            {
                "objectives": [objective_names[first], objective_names[second]],
                "samples": sample_count,
                "pairwise_pareto_points": pair_front_count,
                "global_pareto_points": global_front_count,
                "pairwise_only_points": int(np.count_nonzero(pairwise_only_mask)),
                "global_only_points": int(np.count_nonzero(global_only_mask)),
                "pairwise_and_global_pareto_points": overlap_count,
            }
        )

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return pair_metadata


def save_pareto_onion_plot(
    output_path: Path,
    pca_coordinates: np.ndarray,
    layers: np.ndarray,
    edges: list[tuple[int, int]],
    title: str,
    point_size: float,
    dpi: int,
    sample_groups: np.ndarray | None = None,
    group_labels: list[str] | None = None,
    edge_scopes: list[str] | None = None,
) -> None:
    layer_count = int(np.max(layers)) + 1
    figure_height = max(3.2, 1.0 + 0.55 * layer_count)
    fig, ax = plt.subplots(figsize=(10.2, figure_height))
    x_min, x_max = padded_limits(pca_coordinates)
    y_values = -layers.astype(float)
    layer_sizes = [
        int(np.count_nonzero(layers == layer)) for layer in range(layer_count)
    ]

    if edge_scopes is None:
        edge_scopes = ["within_run"] * len(edges)
    colors = plt.get_cmap("tab20")
    if sample_groups is None:
        draw_edges_by_scope(
            ax,
            pca_coordinates,
            y_values,
            edges,
            edge_scopes,
            "within_run",
            color="0.72",
            linewidth=0.5,
            alpha=0.24,
            label=f"dominance edges (n={edge_scopes.count('within_run')})",
            zorder=1,
        )
    else:
        draw_within_run_edges_by_group(
            ax,
            pca_coordinates,
            y_values,
            edges,
            edge_scopes,
            sample_groups,
            colors,
            linewidth=0.45,
            alpha=0.18,
            zorder=1,
        )
        draw_edges_by_scope(
            ax,
            pca_coordinates,
            y_values,
            edges,
            edge_scopes,
            "cross_run",
            color="0.55",
            linewidth=0.6,
            alpha=0.26,
            label=f"cross-run dominance (n={edge_scopes.count('cross_run')})",
            zorder=2,
        )

    for layer in range(layer_count):
        ax.hlines(-float(layer), x_min, x_max, color="0.82", linewidth=1.2, zorder=0)
    if sample_groups is None:
        for layer in range(layer_count):
            mask = layers == layer
            ax.scatter(
                pca_coordinates[mask],
                y_values[mask],
                s=point_size,
                color=colors(layer % 20),
                edgecolors="black",
                linewidth=0.35,
                alpha=0.9,
                zorder=3,
            )
    else:
        unique_groups = sorted(int(group) for group in np.unique(sample_groups))
        for group in unique_groups:
            mask = sample_groups == group
            label = (
                group_labels[group]
                if group_labels is not None and group < len(group_labels)
                else f"run {group}"
            )
            ax.scatter(
                pca_coordinates[mask],
                y_values[mask],
                s=point_size,
                color=colors(group % 20),
                edgecolors="black",
                linewidth=0.3,
                alpha=0.62,
                zorder=3,
                label=f"{label} (n={int(np.count_nonzero(mask))})",
            )

    ax.set_title(title)
    ax.set_xlabel("PCA 1")
    ax.set_yticks([-layer for layer in range(layer_count)])
    ax.set_yticklabels(
        [f"Layer {layer} (n={layer_sizes[layer]})" for layer in range(layer_count)]
    )
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-layer_count + 0.45, 0.65)
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(
        0.99,
        0.98,
        (
            f"samples: {len(pca_coordinates)}\n"
            f"layers: {layer_count}\n"
            f"Layer 0: {layer_sizes[0]}\n"
            f"dominance edges: {len(edges)}\n"
            f"cross-run edges: {edge_scopes.count('cross_run')}"
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize="small",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "0.75",
            "alpha": 0.9,
        },
    )
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize="small")
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def draw_edges_by_scope(
    ax: Any,
    pca_coordinates: np.ndarray,
    y_values: np.ndarray,
    edges: list[tuple[int, int]],
    edge_scopes: list[str],
    scope: str,
    color: str,
    linewidth: float,
    alpha: float,
    label: str,
    zorder: int,
) -> None:
    matching_edges = [
        edge for edge, edge_scope in zip(edges, edge_scopes) if edge_scope == scope
    ]
    if not matching_edges:
        return
    for index, (source_index, target_index) in enumerate(matching_edges):
        ax.plot(
            [pca_coordinates[source_index], pca_coordinates[target_index]],
            [y_values[source_index], y_values[target_index]],
            color=color,
            linewidth=linewidth,
            alpha=alpha,
            zorder=zorder,
            label=label if index == 0 else None,
        )


def draw_within_run_edges_by_group(
    ax: Any,
    pca_coordinates: np.ndarray,
    y_values: np.ndarray,
    edges: list[tuple[int, int]],
    edge_scopes: list[str],
    sample_groups: np.ndarray,
    colors: Any,
    linewidth: float,
    alpha: float,
    zorder: int,
) -> None:
    for (source_index, target_index), edge_scope in zip(edges, edge_scopes):
        if edge_scope != "within_run":
            continue
        group = int(sample_groups[source_index])
        ax.plot(
            [pca_coordinates[source_index], pca_coordinates[target_index]],
            [y_values[source_index], y_values[target_index]],
            color=colors(group % 20),
            linewidth=linewidth,
            alpha=alpha,
            zorder=zorder,
        )


def objective_axis_label(
    objective_names: list[str],
    objectives_minimize: list[bool],
    objective_index: int,
) -> str:
    direction = "min" if objectives_minimize[objective_index] else "max"
    return f"{objective_names[objective_index]} ({direction})"


def save_multi_objective_progress_plot(
    output_path: Path,
    evaluations: np.ndarray,
    best_so_far_values: np.ndarray,
    objective_names: list[str],
    objectives_minimize: list[bool],
    title: str,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for objective_index, objective_name in enumerate(objective_names):
        direction = "min" if objectives_minimize[objective_index] else "max"
        ax.plot(
            evaluations,
            best_so_far_values[:, objective_index],
            label=f"{objective_name} ({direction})",
            linewidth=1.6,
        )

    ax.set_title(title)
    ax.set_xlabel("Evaluation count")
    ax.set_ylabel("Best value achieved")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
