from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.experiment import Experiment, JsonDict

from .base import Analyzer, AnalyzerLevel
from .pca import (
    load_trace_steps,
    pad_sample,
    project_with_pca,
    samples_by_step,
    save_path_animation,
    split_frames,
    write_metadata,
)

__all__ = [
    "PCASearchPathAnalyzer",
]


@dataclass
class PCASearchPathAnalyzer(Analyzer):
    name: str = "pca_search_path"
    level: AnalyzerLevel = "run"
    output_filename: str = "pca_search_path.gif"
    frame_interval_ms: int = 250
    dpi: int = 110

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        analysis_dir = run_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = analysis_dir / f"{self.name}.json"

        steps = load_trace_steps(run_dir / "trace.jsonl")
        if not steps:
            write_metadata(metadata_path, self.skipped("No trace steps were found."))
            return

        frames = samples_by_step(steps)
        samples = [sample for frame in frames for sample in frame]
        if not samples:
            write_metadata(
                metadata_path,
                self.skipped("No numeric vector current_solutions were found."),
            )
            return

        width = max(sample.shape[0] for sample in samples)
        matrix = np.vstack([pad_sample(sample, width) for sample in samples])
        projection, basis, center, variance = project_with_pca(matrix)
        projected_frames = split_frames(projection, [len(frame) for frame in frames])
        output_path = analysis_dir / self.output_filename
        save_path_animation(
            projected_frames,
            output_path,
            title=f"{run_dir.name}: PCA search path",
            frame_interval_ms=self.frame_interval_ms,
            dpi=self.dpi,
        )
        write_metadata(
            metadata_path,
            {
                "status": "complete",
                "output": str(output_path.relative_to(run_dir)),
                "steps": len(frames),
                "samples": int(matrix.shape[0]),
                "max_samples_per_step": max(len(frame) for frame in frames),
                "original_dimension": int(width),
                "pca_center": center.tolist(),
                "pca_components": basis.tolist(),
                "explained_variance": variance.tolist(),
                "limitations": [
                    "PCA is fitted to the run's recorded current_solutions.",
                    (
                        "Non-numeric, ragged, non-finite, or numerically unsafe "
                        "solutions are ignored."
                    ),
                    (
                        "For population-based runs, the blue path follows "
                        "the population centroid for each step."
                    ),
                ],
            },
        )

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        raise NotImplementedError("PCASearchPathAnalyzer is a run-level analyzer.")

    def skipped(self, reason: str) -> JsonDict:
        return {
            "status": "skipped",
            "reason": reason,
            "limitations": [
                (
                    "This analyzer requires numeric vector current_solutions "
                    "in trace.jsonl with finite, numerically safe values."
                )
            ],
        }
