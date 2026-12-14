from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import tempfile

import numpy as np

from src.experiment import Experiment, JsonDict
from src.storage import write_json

from .base import Analyzer, AnalyzerLevel
from .common import completed_run_dirs
from .lons import (
    BasinAssignment,
    ExperimentSampledApproximateLONAnalyzer,
    KNearestBestWalkBasinAssignment,
    ParetoDominanceNeighborComparison,
    RadiusBestWalkBasinAssignment,
    SampleOnlyApproximateLONAnalyzer,
    SGDFiniteDifferenceBasinAssignment,
)
from .multiobjective import (
    ExperimentParetoOnionAnalyzer,
    InteractiveExperimentParetoOnionAnalyzer,
    comparable_objective_values,
    objective_labels,
    pareto_front_mask,
)
from .obn import (
    BestIndividualPerGenerationSpotDetector,
    ConsecutiveSpotTransitionPolicy,
    EarthMoverPopulationSpotMatcher,
    ExactGenotypeSpotMatcher,
    MultiObjectiveHypervolumeBestSpotDetector,
    MultiObjectiveWholePopulationGenomeSpotDetector,
    OBNAnalysisMethod,
    OBNGraphArtifactsAnalyzer,
    OBNGraphMetricsAnalyzer,
    OptimizationBehaviorNetworkAnalyzer,
    WholePopulationGenomeSpotDetector,
)
from .pca import (
    load_trace_steps,
    numeric_vector,
    pad_sample,
    project_with_pca,
    samples_by_step,
    save_parallel_runs_animation,
    split_frames,
    write_metadata,
)

cache_dir = Path(tempfile.gettempdir()) / "alice-cache"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir / "xdg"))

import matplotlib.pyplot as plt

__all__ = [
    "BasinAssignment",
    "ExperimentSampledApproximateLONAnalyzer",
    "ExperimentParetoOnionAnalyzer",
    "InteractiveExperimentParetoOnionAnalyzer",
    "KNearestBestWalkBasinAssignment",
    "FinalPopulationMDSHypervolumeAnalyzer",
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
    "WholePopulationGenomeSpotDetector",
    "ParetoDominanceNeighborComparison",
    "PCAParallelRunsAnalyzer",
    "RadiusBestWalkBasinAssignment",
    "SampleOnlyApproximateLONAnalyzer",
    "SGDFiniteDifferenceBasinAssignment",
]


@dataclass
class FinalPopulationMDSHypervolumeAnalyzer(Analyzer):
    name: str = "final_population_mds_hypervolume"
    level: AnalyzerLevel = "experiment"
    output_filename: str = "final_population_mds_hypervolume.png"
    data_filename: str = "final_population_mds_hypervolume_data.json"
    color_seed: int = 90210
    dpi: int = 120

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        raise NotImplementedError(
            "FinalPopulationMDSHypervolumeAnalyzer is an experiment-level analyzer."
        )

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        analysis_dir = experiment_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = analysis_dir / f"{self.name}.json"

        problem = getattr(experiment, "problem", None)
        objective_count = int(getattr(problem, "objective_count", 1))
        objectives_minimize = list(
            getattr(problem, "objectives_minimize", [True] * objective_count)
        )
        if objective_count != 2:
            write_json(
                metadata_path,
                self.skipped(
                    "Exclusive hypervolume contribution is currently implemented "
                    "for two objectives."
                ),
            )
            return

        run_records = []
        all_solutions = []
        all_objectives = []
        for run_dir in completed_run_dirs(experiment_dir):
            steps = load_trace_steps(run_dir / "trace.jsonl")
            if not steps:
                continue
            final_solutions = []
            final_objectives = []
            for raw_solution in steps[-1].get("current_solutions") or []:
                vector = numeric_vector(raw_solution)
                if vector is None:
                    continue
                try:
                    objectives = np.asarray(problem.evaluate(vector), dtype=float).reshape(-1)
                except (TypeError, ValueError):
                    continue
                if (
                    objectives.size != objective_count
                    or not np.all(np.isfinite(objectives))
                ):
                    continue
                final_solutions.append(vector)
                final_objectives.append(objectives)
            if not final_solutions:
                continue
            solution_matrix = pad_matrix_rows(final_solutions)
            objective_matrix = np.vstack(final_objectives)
            contributions = exclusive_hypervolume_contributions_2d(
                objective_matrix,
                objectives_minimize,
            )
            run_records.append(
                {
                    "run_dir": run_dir,
                    "solutions": solution_matrix,
                    "objectives": objective_matrix,
                    "contributions": contributions,
                }
            )
            all_solutions.extend(final_solutions)
            all_objectives.append(objective_matrix)

        if not run_records:
            write_json(
                metadata_path,
                self.skipped("No completed runs with numeric final populations found."),
            )
            return

        width = max(solution.shape[0] for solution in all_solutions)
        solution_matrix = np.vstack([pad_sample(solution, width) for solution in all_solutions])
        mds_axis, eigenvalue = classical_mds_1d(solution_matrix)

        rng = np.random.default_rng(self.color_seed)
        colors = [
            tuple(float(channel) for channel in rng.uniform(0.1, 0.9, size=3))
            for _ in run_records
        ]

        fig, ax = plt.subplots(figsize=(8, 4.8))
        cursor = 0
        output_runs = []
        for run_index, (record, color) in enumerate(zip(run_records, colors)):
            count = int(record["solutions"].shape[0])
            x_values = mds_axis[cursor : cursor + count]
            cursor += count
            contributions = record["contributions"]
            ax.scatter(
                x_values,
                contributions,
                s=34,
                alpha=0.78,
                color=color,
                edgecolors="white",
                linewidths=0.35,
                label=record["run_dir"].name,
            )
            output_runs.append(
                {
                    "run": record["run_dir"].name,
                    "color": [round(channel, 6) for channel in color],
                    "points": [
                        {
                            "mds_x": float(x),
                            "hypervolume_contribution": float(contribution),
                            "objectives": objective.tolist(),
                            "solution": solution.tolist(),
                        }
                        for x, contribution, objective, solution in zip(
                            x_values,
                            contributions,
                            record["objectives"],
                            record["solutions"],
                        )
                    ],
                }
            )

        labels = objective_labels(problem, objective_count)
        ax.set_title(f"{experiment_dir.name}: final population MDS vs hypervolume")
        ax.set_xlabel("MDS-1 over final population solution vectors")
        ax.set_ylabel("exclusive hypervolume contribution")
        ax.grid(True, alpha=0.25)
        if len(run_records) <= 12:
            ax.legend(loc="best", fontsize="small", frameon=False)
        fig.tight_layout()

        output_path = analysis_dir / self.output_filename
        data_path = analysis_dir / self.data_filename
        fig.savefig(output_path, dpi=self.dpi)
        plt.close(fig)

        write_json(
            data_path,
            {
                "schema": "alice.final_population_mds_hypervolume.v1",
                "experiment": experiment_dir.name,
                "objective_labels": labels,
                "objectives_minimize": objectives_minimize,
                "mds": {
                    "method": "classical_1d_mds",
                    "distance": "euclidean_on_padded_solution_vectors",
                    "leading_eigenvalue": float(eigenvalue),
                },
                "runs": output_runs,
            },
        )
        write_json(
            metadata_path,
            {
                "status": "complete",
                "output": str(output_path.relative_to(experiment_dir)),
                "data": str(data_path.relative_to(experiment_dir)),
                "runs": len(run_records),
                "points": int(solution_matrix.shape[0]),
                "solution_dimension": int(width),
                "objective_count": objective_count,
                "objectives_minimize": objectives_minimize,
                "color_seed": self.color_seed,
                "limitations": [
                    "MDS is fitted only on final-population individuals from completed runs.",
                    "Exclusive hypervolume contribution is computed within each run's final population.",
                    "The two-objective hypervolume reference point is inferred from each run's final objective range.",
                ],
            },
        )

    def skipped(self, reason: str) -> JsonDict:
        return {
            "status": "skipped",
            "reason": reason,
            "limitations": [
                "Requires a two-objective problem and completed runs with numeric final populations.",
            ],
        }

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data.update(
            {
                "output_filename": self.output_filename,
                "data_filename": self.data_filename,
                "color_seed": self.color_seed,
                "dpi": self.dpi,
            }
        )
        return data


def pad_matrix_rows(rows: list[np.ndarray]) -> np.ndarray:
    width = max(row.shape[0] for row in rows)
    return np.vstack([pad_sample(row, width) for row in rows])


def classical_mds_1d(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    if matrix.shape[0] == 1:
        return np.zeros(1, dtype=float), 0.0
    difference = matrix[:, None, :] - matrix[None, :, :]
    squared_distances = np.sum(difference * difference, axis=2)
    count = matrix.shape[0]
    centering = np.eye(count) - np.full((count, count), 1.0 / count)
    gram = -0.5 * centering @ squared_distances @ centering
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    index = int(np.argmax(eigenvalues))
    eigenvalue = max(float(eigenvalues[index]), 0.0)
    axis = eigenvectors[:, index] * np.sqrt(eigenvalue)
    if np.sum(axis) < 0.0:
        axis = -axis
    return axis, eigenvalue


def exclusive_hypervolume_contributions_2d(
    objective_matrix: np.ndarray,
    objectives_minimize: list[bool],
) -> np.ndarray:
    front_mask = pareto_front_mask(objective_matrix, objectives_minimize)
    comparable = comparable_objective_values(objective_matrix, objectives_minimize)
    front_indices = np.flatnonzero(front_mask)
    contributions = np.zeros(objective_matrix.shape[0], dtype=float)
    if front_indices.size == 0:
        return contributions
    front = comparable[front_indices]
    span = np.ptp(comparable, axis=0)
    padding = np.where(span > 0.0, span * 0.1, 1.0)
    reference = np.max(comparable, axis=0) + padding
    total = hypervolume_2d_minimization(front, reference)
    for output_index, original_index in enumerate(front_indices):
        reduced = np.delete(front, output_index, axis=0)
        contributions[original_index] = max(
            0.0,
            total - hypervolume_2d_minimization(reduced, reference),
        )
    return contributions


def hypervolume_2d_minimization(points: np.ndarray, reference: np.ndarray) -> float:
    if points.size == 0:
        return 0.0
    order = np.argsort(points[:, 0])
    sorted_points = points[order]
    area = 0.0
    previous_y = float(reference[1])
    for x_value, y_value in sorted_points:
        width = max(0.0, float(reference[0] - x_value))
        height = max(0.0, previous_y - float(y_value))
        area += width * height
        previous_y = min(previous_y, float(y_value))
    return float(area)


@dataclass
class PCAParallelRunsAnalyzer(Analyzer):
    name: str = "pca_parallel_runs"
    level: AnalyzerLevel = "experiment"
    output_filename: str = "pca_parallel_runs.gif"
    frame_interval_ms: int = 250
    dpi: int = 110

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        raise NotImplementedError(
            "PCAParallelRunsAnalyzer is an experiment-level analyzer."
        )

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        analysis_dir = experiment_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = analysis_dir / f"{self.name}.json"

        run_data = []
        all_samples = []
        for run_dir in completed_run_dirs(experiment_dir):
            frames = samples_by_step(load_trace_steps(run_dir / "trace.jsonl"))
            samples = [sample for frame in frames for sample in frame]
            if not samples:
                continue
            run_data.append({"run_dir": run_dir, "frames": frames, "samples": samples})
            all_samples.extend(samples)

        if not run_data:
            write_metadata(
                metadata_path,
                self.skipped("No completed runs with numeric current_solutions found."),
            )
            return

        width = max(sample.shape[0] for sample in all_samples)
        matrix = np.vstack([pad_sample(sample, width) for sample in all_samples])
        projection, basis, center, variance = project_with_pca(matrix)

        projected_runs = []
        cursor = 0
        for item in run_data:
            frames = item["frames"]
            counts = [len(frame) for frame in frames]
            sample_count = sum(counts)
            projected = projection[cursor : cursor + sample_count]
            projected_runs.append(split_frames(projected, counts))
            cursor += sample_count

        output_path = analysis_dir / self.output_filename
        save_parallel_runs_animation(
            projected_runs,
            [item["run_dir"].name for item in run_data],
            output_path,
            title=f"{experiment_dir.name}: PCA parallel runs",
            frame_interval_ms=self.frame_interval_ms,
            dpi=self.dpi,
        )
        write_metadata(
            metadata_path,
            {
                "status": "complete",
                "output": str(output_path.relative_to(experiment_dir)),
                "runs": len(run_data),
                "steps": max(len(item["frames"]) for item in run_data),
                "samples": int(matrix.shape[0]),
                "max_samples_per_step": max(
                    len(frame)
                    for item in run_data
                    for frame in item["frames"]
                ),
                "original_dimension": int(width),
                "pca_center": center.tolist(),
                "pca_components": basis.tolist(),
                "explained_variance": variance.tolist(),
                "included_runs": [item["run_dir"].name for item in run_data],
                "limitations": [
                    "PCA is fitted across all included completed runs.",
                    (
                        "Non-numeric, ragged, non-finite, or numerically unsafe "
                        "solutions are ignored."
                    ),
                    (
                        "Each run is animated in the shared PCA space; line "
                        "segments follow each run's per-step population centroid."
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
                    "This analyzer requires completed runs with numeric vector "
                    "current_solutions in trace.jsonl with finite, numerically safe values."
                )
            ],
        }
