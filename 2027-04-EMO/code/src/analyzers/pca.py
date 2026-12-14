from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from src.experiment import JsonDict, to_jsonable

cache_dir = Path(tempfile.gettempdir()) / "alice-cache"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir / "xdg"))

import matplotlib.animation as animation
import matplotlib.pyplot as plt


MAX_PCA_COORDINATE_ABS = 1e100


def load_trace_steps(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def samples_by_step(steps: list[dict[str, Any]]) -> list[list[np.ndarray]]:
    frames: list[list[np.ndarray]] = []
    for step in steps:
        frame: list[np.ndarray] = []
        for sample in step.get("current_solutions") or []:
            vector = numeric_vector(sample)
            if vector is not None:
                frame.append(vector)
        frames.append(frame)
    return frames


def numeric_vector(value: Any) -> np.ndarray | None:
    try:
        vector = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if vector.size == 0 or not np.all(np.isfinite(vector)):
        return None
    # Extremely large finite coordinates can still overflow PCA centering/SVD.
    if np.any(np.abs(vector) > MAX_PCA_COORDINATE_ABS):
        return None
    return vector


def pad_sample(sample: np.ndarray, width: int) -> np.ndarray:
    if sample.shape[0] == width:
        return sample
    padded = np.zeros(width, dtype=float)
    padded[: sample.shape[0]] = sample
    return padded


def project_with_pca(
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    center = np.mean(matrix, axis=0)
    centered = matrix - center
    if matrix.shape[0] < 2 or np.allclose(centered, 0.0):
        basis = default_basis(matrix.shape[1])
        return project_centered(centered, basis), basis, center, np.zeros(2, dtype=float)

    _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
    basis = np.zeros((2, matrix.shape[1]), dtype=float)
    components = min(2, vh.shape[0])
    basis[:components, :] = vh[:components, :]
    if components < 2:
        basis[components:, :] = default_basis(matrix.shape[1])[components:, :]

    projected = project_centered(centered, basis)
    denominator = max(matrix.shape[0] - 1, 1)
    variance = np.zeros(2, dtype=float)
    variance[:components] = (singular_values[:components] ** 2) / denominator
    return projected, basis, center, variance


def project_centered(centered: np.ndarray, basis: np.ndarray) -> np.ndarray:
    columns = [np.sum(centered * component, axis=1) for component in basis]
    return np.column_stack(columns)


def default_basis(dimension: int) -> np.ndarray:
    basis = np.zeros((2, dimension), dtype=float)
    if dimension > 0:
        basis[0, 0] = 1.0
    if dimension > 1:
        basis[1, 1] = 1.0
    return basis


def split_frames(points: np.ndarray, counts: list[int]) -> list[np.ndarray]:
    frames = []
    index = 0
    for count in counts:
        frames.append(points[index : index + count])
        index += count
    return frames


def centroids_by_frame(frames: list[np.ndarray]) -> np.ndarray:
    centroids = []
    last_centroid = np.zeros(2, dtype=float)
    for frame in frames:
        if len(frame) > 0:
            last_centroid = np.mean(frame, axis=0)
        centroids.append(last_centroid)
    return np.vstack(centroids)


def save_path_animation(
    frames: list[np.ndarray],
    output_path: Path,
    title: str,
    frame_interval_ms: int,
    dpi: int,
) -> None:
    all_points = stack_nonempty_frames(frames)
    x_min, x_max = padded_limits(all_points[:, 0])
    y_min, y_max = padded_limits(all_points[:, 1])

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.25)

    ax.scatter(all_points[:, 0], all_points[:, 1], s=8, color="0.82", label="visited")
    centroid_points = centroids_by_frame(frames)
    trail_line, = ax.plot([], [], color="tab:blue", linewidth=1.5, label="centroid")
    current_points = ax.scatter([], [], s=34, color="tab:orange", label="current")
    centroid_marker = ax.scatter([], [], s=56, color="tab:blue", label="step centroid")
    ax.legend(loc="best")

    def update(frame_index: int) -> tuple[Any, ...]:
        frame = frames[frame_index]
        centroid_trail = centroid_points[: frame_index + 1]
        trail_line.set_data(centroid_trail[:, 0], centroid_trail[:, 1])
        if len(frame) > 0:
            current_points.set_offsets(frame)
            centroid_marker.set_offsets(centroid_points[frame_index : frame_index + 1])
        else:
            current_points.set_offsets(np.empty((0, 2)))
            centroid_marker.set_offsets(np.empty((0, 2)))
        ax.set_title(f"{title} - step {frame_index}")
        return trail_line, current_points, centroid_marker

    save_animation(fig, update, len(frames), output_path, frame_interval_ms, dpi)


def save_parallel_runs_animation(
    run_frames: list[list[np.ndarray]],
    run_labels: list[str],
    output_path: Path,
    title: str,
    frame_interval_ms: int,
    dpi: int,
) -> None:
    all_points = stack_nonempty_frames(
        [frame for frames in run_frames for frame in frames]
    )
    x_min, x_max = padded_limits(all_points[:, 0])
    y_min, y_max = padded_limits(all_points[:, 1])
    max_steps = max(len(frames) for frames in run_frames)
    centroid_trails = [centroids_by_frame(frames) for frames in run_frames]
    colors = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.25)
    ax.scatter(all_points[:, 0], all_points[:, 1], s=6, color="0.86", label="visited")

    trail_lines = []
    current_points = []
    centroid_markers = []
    for run_index, label in enumerate(run_labels):
        color = colors(run_index % 10)
        line, = ax.plot([], [], color=color, linewidth=1.4, label=label)
        trail_lines.append(line)
        current_points.append(ax.scatter([], [], s=26, color=color, alpha=0.75))
        centroid_markers.append(
            ax.scatter([], [], s=54, color=color, edgecolor="black", linewidth=0.4)
        )
    ax.legend(loc="best", fontsize="small")

    def update(frame_index: int) -> tuple[Any, ...]:
        artists: list[Any] = []
        for run_index, frames in enumerate(run_frames):
            step_index = min(frame_index, len(frames) - 1)
            frame = frames[step_index]
            trail = centroid_trails[run_index][: step_index + 1]
            trail_lines[run_index].set_data(trail[:, 0], trail[:, 1])
            artists.append(trail_lines[run_index])
            if len(frame) > 0:
                current_points[run_index].set_offsets(frame)
                centroid_markers[run_index].set_offsets(trail[-1:])
            else:
                current_points[run_index].set_offsets(np.empty((0, 2)))
                centroid_markers[run_index].set_offsets(np.empty((0, 2)))
            artists.extend([current_points[run_index], centroid_markers[run_index]])
        ax.set_title(f"{title} - step {frame_index}")
        return tuple(artists)

    save_animation(fig, update, max_steps, output_path, frame_interval_ms, dpi)


def stack_nonempty_frames(frames: list[np.ndarray]) -> np.ndarray:
    return np.vstack([frame for frame in frames if len(frame) > 0])


def save_animation(
    fig: Any,
    update: Any,
    frame_count: int,
    output_path: Path,
    frame_interval_ms: int,
    dpi: int,
) -> None:
    movie = animation.FuncAnimation(
        fig,
        update,
        frames=frame_count,
        interval=frame_interval_ms,
        blit=False,
        repeat=True,
    )
    try:
        movie.save(
            output_path,
            writer=animation.PillowWriter(fps=gif_fps(frame_interval_ms)),
            dpi=dpi,
        )
    finally:
        plt.close(fig)


def padded_limits(values: np.ndarray) -> tuple[float, float]:
    low = float(np.min(values))
    high = float(np.max(values))
    if np.isclose(low, high):
        return low - 1.0, high + 1.0
    padding = 0.08 * (high - low)
    return low - padding, high + padding


def gif_fps(frame_interval_ms: int) -> int:
    if frame_interval_ms <= 0:
        return 4
    return max(1, int(round(1000 / frame_interval_ms)))


def write_metadata(path: Path, data: JsonDict) -> None:
    path.write_text(json.dumps(to_jsonable(data), indent=2, sort_keys=True) + "\n")
