from __future__ import annotations

import json
import os
import pickle
import tempfile
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import dill
except ImportError:
    dill = None

cache_dir = Path(tempfile.gettempdir()) / "alice-cache"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir / "xdg"))

import matplotlib.pyplot as plt


@dataclass(frozen=True)
class ObjectiveCurve:
    evaluations: list[int]
    current_values: list[float]
    best_values: list[float]
    minimize: bool = True


def refresh_experiment_plots(experiment_dir: Path) -> None:
    curves = []
    for run_dir in completed_run_dirs(experiment_dir):
        curve = save_run_progress_plot(run_dir)
        if curve is not None:
            curves.append(curve)
    save_experiment_progress_plot(experiment_dir, curves)


def save_run_progress_plot(run_dir: Path) -> ObjectiveCurve | None:
    curve = load_objective_curve(run_dir)
    if curve is None:
        return None

    plt.figure()
    plt.plot(
        curve.evaluations,
        curve.current_values,
        label="current",
        color="tab:blue",
    )
    plt.plot(
        curve.evaluations,
        curve.best_values,
        label="best so far",
        color="tab:orange",
    )
    plt.xlabel("Evaluation count")
    plt.ylabel("Objective value")
    plt.title(run_dir.name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(run_dir / "overview.png")
    plt.close()

    return curve


def save_experiment_progress_plot(
    experiment_dir: Path,
    curves: list[ObjectiveCurve] | None = None,
) -> None:
    if curves is None:
        curves = [
            curve
            for run_dir in completed_run_dirs(experiment_dir)
            if (curve := load_objective_curve(run_dir)) is not None
        ]

    if not curves:
        return

    current_summary = summarize_by_iteration(curves, "current_values")
    best_summary = summarize_by_iteration(curves, "best_values")

    plt.figure()
    plot_summary(current_summary, "current mean", "tab:blue")
    plot_summary(best_summary, "best-so-far mean", "tab:orange")
    plt.xlabel("Iteration")
    plt.ylabel("Objective value")
    plt.title(experiment_dir.name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(experiment_dir / "progress.png")
    plt.close()


def plot_summary(summary: dict[str, np.ndarray], label: str, color: str) -> None:
    evaluations = summary["evaluations"]
    mean = summary["mean"]
    std = summary["std"]
    plt.plot(evaluations, mean, label=label, color=color)
    plt.fill_between(evaluations, mean - std, mean + std, color=color, alpha=0.2)


def summarize_by_evaluation(
    curves: list[ObjectiveCurve],
    value_attribute: str,
) -> dict[str, np.ndarray]:
    grouped: dict[int, list[float]] = {}
    for curve in curves:
        values = getattr(curve, value_attribute)
        for evaluation, value in zip(curve.evaluations, values):
            grouped.setdefault(evaluation, []).append(value)

    evaluations = np.array(sorted(grouped), dtype=int)
    means = np.array([np.mean(grouped[evaluation]) for evaluation in evaluations])
    stds = np.array([np.std(grouped[evaluation]) for evaluation in evaluations])
    return {"evaluations": evaluations, "mean": means, "std": stds}


def summarize_by_iteration(
    curves: list[ObjectiveCurve],
    value_attribute: str,
) -> dict[str, np.ndarray]:
    max_length = max(len(getattr(curve, value_attribute)) for curve in curves)
    indices = np.arange(max_length, dtype=int)
    means = []
    stds = []
    for index in indices:
        values = [
            getattr(curve, value_attribute)[index]
            for curve in curves
            if index < len(getattr(curve, value_attribute))
        ]
        means.append(float(np.mean(values)))
        stds.append(float(np.std(values)))
    return {
        "evaluations": indices,
        "mean": np.array(means),
        "std": np.array(stds),
    }


def load_objective_curve(run_dir: Path) -> ObjectiveCurve | None:
    return load_alice_curve(run_dir) or load_ioh_curve(run_dir)


def load_alice_curve(run_dir: Path) -> ObjectiveCurve | None:
    from .storage import read_json
    result_path = run_dir / "result.json"
    if result_path.exists():
        history = read_json(result_path).get("metadata", {}).get("fitness_history", {})
        steps = history.get("steps", [])
        directions = history.get("objectives_minimize", [])
        if steps and len(directions) == 1:
            minimize = bool(directions[0])
            steps = [s for s in steps if s[2]]
            values = [(min(s[2]) if minimize else max(s[2])) for s in steps]
            if values:
                return ObjectiveCurve([int(s[1]) for s in steps], values,
                                      best_so_far(values, minimize), minimize)
    trace_path = run_dir / "trace.jsonl"
    if not trace_path.exists():
        return None

    problem = load_problem(run_dir)
    if problem is None or not hasattr(problem, "evaluate"):
        return None

    if int(getattr(problem, "objective_count", 1)) > 1:
        return None

    minimize = bool(getattr(problem, "minimize", True))
    evaluations: list[int] = []
    current_values: list[float] = []

    for line in trace_path.read_text().splitlines():
        step = json.loads(line)
        current = step.get("current_solutions") or []
        if not current:
            continue

        values = [float(problem.evaluate(solution)) for solution in current]
        current_value = min(values) if minimize else max(values)
        evaluations.append(int(step["evaluation_count"]))
        current_values.append(current_value)

    if not evaluations:
        return None

    return ObjectiveCurve(
        evaluations=evaluations,
        current_values=current_values,
        best_values=best_so_far(current_values, minimize),
        minimize=minimize,
    )


def load_ioh_curve(run_dir: Path) -> ObjectiveCurve | None:
    metadata_files = sorted((run_dir / "ioh" / "ioh_data").glob("IOHprofiler_*.json"))
    for metadata_path in metadata_files:
        curve = load_ioh_curve_from_metadata(metadata_path)
        if curve is not None:
            return curve
    return None


def load_ioh_curve_from_metadata(metadata_path: Path) -> ObjectiveCurve | None:
    metadata = json.loads(metadata_path.read_text())
    minimize = not bool(metadata.get("maximization", False))

    evaluations: list[int] = []
    current_values: list[float] = []
    for scenario in metadata.get("scenarios", []):
        data_path = metadata_path.parent / scenario["path"]
        if not data_path.exists():
            continue
        data = read_ioh_dat(data_path)
        evaluations.extend(data["evaluations"])
        current_values.extend(data["raw_y"])

    if not evaluations:
        return None

    pairs = sorted(zip(evaluations, current_values), key=lambda item: item[0])
    sorted_evaluations = [evaluation for evaluation, _ in pairs]
    sorted_values = [value for _, value in pairs]
    return ObjectiveCurve(
        evaluations=sorted_evaluations,
        current_values=sorted_values,
        best_values=best_so_far(sorted_values, minimize),
        minimize=minimize,
    )


def read_ioh_dat(path: Path) -> dict[str, list[float]]:
    lines = path.read_text().splitlines()
    if not lines:
        return {"evaluations": [], "raw_y": []}

    header = lines[0].split()
    evaluation_index = header.index("evaluations")
    raw_y_index = header.index("raw_y")
    evaluations: list[int] = []
    raw_y: list[float] = []

    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split()
        evaluations.append(int(float(parts[evaluation_index])))
        raw_y.append(float(parts[raw_y_index]))

    return {"evaluations": evaluations, "raw_y": raw_y}


def best_so_far(values: list[float], minimize: bool) -> list[float]:
    best_values = []
    best = values[0]
    for value in values:
        if minimize:
            best = min(best, value)
        else:
            best = max(best, value)
        best_values.append(best)
    return best_values


def completed_run_dirs(experiment_dir: Path) -> list[Path]:
    run_dirs = []
    for run_dir in sorted(experiment_dir.glob("run-*")):
        status_path = run_dir / "status.json"
        if not status_path.exists():
            continue
        status = json.loads(status_path.read_text())
        if status.get("status") == "complete":
            run_dirs.append(run_dir)
    return run_dirs


def load_pickle(path: Path) -> Any:
    shared_snapshot = False
    if path.name == "experiment.pkl" and not path.exists() and path.with_suffix(".json").exists():
        reference = json.loads(path.with_suffix(".json").read_text())
        if reference.get("schema") == "alice.experiment_reference.v1":
            from .storage import resolve_experiment_artifact
            path = resolve_experiment_artifact(path, reference)
            shared_snapshot = True
    try:
        with path.open("rb") as handle:
            if dill is not None:
                return dill.load(handle)
            return pickle.load(handle)
    except Exception:
        if shared_snapshot:
            raise
        return None


def load_problem(run_dir: Path) -> Any:
    experiment = load_pickle(run_dir / "experiment.pkl")
    problem = getattr(experiment, "problem", None)
    if problem is not None:
        return problem
    return load_problem_from_json(run_dir / "experiment.json")


def load_problem_from_json(path: Path) -> Any:
    if not path.exists():
        return None
    from .storage import read_json
    data = read_json(path)
    problem_data = data.get("problem")
    if not isinstance(problem_data, dict):
        return None

    class_path = problem_data.get("class")
    if isinstance(class_path, str):
        problem_class = import_class(class_path)
        if problem_class is not None:
            try:
                return problem_class(dimension=problem_data.get("dimension", 5))
            except TypeError:
                try:
                    return problem_class()
                except TypeError:
                    return None

    return load_problem_by_name(problem_data.get("name"), problem_data.get("dimension", 5))


def import_class(class_path: str) -> Any:
    module_name, _, attribute = class_path.rpartition(".")
    if not module_name or not attribute:
        return None
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    return getattr(module, attribute, None)


def load_problem_by_name(name: Any, dimension: Any) -> Any:
    from src.problems import (
        GriewankProblem,
        RastriginProblem,
        RosenbrockProblem,
        SchwefelProblem,
        SphereProblem,
    )

    if name == "sphere":
        return SphereProblem(dimension=int(dimension))
    if name == "schwefel":
        return SchwefelProblem(dimension=int(dimension))
    if name == "rastrigin":
        return RastriginProblem(dimension=int(dimension))
    if name == "rosenbrock":
        return RosenbrockProblem(dimension=int(dimension))
    if name == "griewank":
        return GriewankProblem(dimension=int(dimension))
    return None
