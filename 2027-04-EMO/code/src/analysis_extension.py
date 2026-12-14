"""Additive, analysis-only work on an existing study snapshot."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .experiment import Experiment, JsonDict, to_jsonable
from .runner import (
    ExperimentRunner,
    comparable_experiment_settings,
    completed_run_dirs,
    load_experiment,
    lower_process_priority,
    qualified_experiment_name,
)
from .storage import read_json


_SAFE_NAME = re.compile(r"[a-z][a-z0-9_.-]*\Z")


@dataclass
class AnalysisExtension:
    """Analyzers to add without changing the original experiment setups.

    The lists use the same analyzer interfaces as ordinary Alice setups. Their
    output paths must be new names: this mode deliberately does not archive or
    clear existing analysis products.
    """

    name: str
    setup_analyzers: list[Any] = field(default_factory=list)
    run_analyzers: list[Any] = field(default_factory=list)
    experiment_analyzers: list[Any] = field(default_factory=list)
    line_analyzers: list[Any] = field(default_factory=list)
    study_analyzers: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not _SAFE_NAME.fullmatch(self.name):
            raise ValueError("Extension name must be a lowercase, path-safe identifier.")
        for level in ("setup", "run", "experiment", "line", "study"):
            analyzers = getattr(self, f"{level}_analyzers")
            names = [str(getattr(analyzer, "name", "")) for analyzer in analyzers]
            if len(set(names)) != len(names) or any(not name for name in names):
                raise ValueError(f"Extension {level} analyzers need distinct nonempty names.")
            if any(getattr(analyzer, "level", None) != level for analyzer in analyzers):
                raise ValueError(f"Extension {level} analyzer has the wrong level.")

    def to_json(self) -> JsonDict:
        return to_jsonable({
            "name": self.name,
            **{
                f"{level}_analyzers": [analyzer.to_json() for analyzer in getattr(self, f"{level}_analyzers")]
                for level in ("setup", "run", "experiment", "line", "study")
            },
        })


def load_extension(path: Path) -> AnalysisExtension:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"No re-setup file: {path}")
    spec = importlib.util.spec_from_file_location(f"alice_extension_{hashlib.sha256(str(path).encode()).hexdigest()[:16]}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load re-setup file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    setup = getattr(module, "setup", None)
    if not callable(setup):
        raise TypeError(f"{path} must define setup() returning AnalysisExtension.")
    value = setup()
    if not isinstance(value, AnalysisExtension):
        raise TypeError(f"{path} setup() must return AnalysisExtension.")
    return value


def completed_experiment(experiment_dir: Path) -> Experiment:
    """Load historical setup and reject drift from its saved run settings."""
    runs = completed_run_dirs(experiment_dir)
    if not runs:
        raise ValueError(f"No completed runs in {experiment_dir}")
    experiment = load_experiment(experiment_dir / "setup.py")
    current = comparable_experiment_settings(experiment.to_json())
    for run_dir in runs:
        saved = read_json(run_dir / "experiment.json")
        if not equivalent_saved_settings(comparable_experiment_settings(saved), current):
            raise ValueError(
                f"Saved run configuration differs from {experiment_dir / 'setup.py'}: {run_dir}"
            )
    return experiment


def equivalent_saved_settings(saved: Any, current: Any) -> bool:
    """Ignore only float round-trip noise in historical configuration JSON.

    All mapping keys, collection lengths, types other than floats, and discrete
    values must still agree. This tolerance covers last-bit reconstruction of
    stored benchmark transforms (including near-zero table entries) without
    permitting a meaningful settings drift.
    """
    if isinstance(saved, dict) and isinstance(current, dict):
        return saved.keys() == current.keys() and all(
            equivalent_saved_settings(saved[key], current[key]) for key in saved
        )
    if isinstance(saved, list) and isinstance(current, list):
        return len(saved) == len(current) and all(
            equivalent_saved_settings(left, right)
            for left, right in zip(saved, current)
        )
    if isinstance(saved, float) and isinstance(current, float):
        return math.isclose(saved, current, rel_tol=1e-12, abs_tol=1e-15)
    return type(saved) is type(current) and saved == current


@dataclass(frozen=True)
class ExtensionTask:
    level: str
    analyzer_index: int
    scope: Path
    experiment_dir: Path | None = None
    selected_experiments: tuple[Path, ...] = ()

    def key(self, study_dir: Path) -> str:
        return f"{self.level}/{self.scope.resolve().relative_to(study_dir.resolve()).as_posix()}/{self.analyzer_index}"


def execute_extension_task(task: ExtensionTask, re_setup_path: Path) -> None:
    plan = load_extension(re_setup_path)
    analyzer = getattr(plan, f"{task.level}_analyzers")[task.analyzer_index]
    if task.level == "study":
        analyzer.analyze_study(task.scope, list(task.selected_experiments))
    elif task.level == "line":
        analyzer.analyze_line(task.scope, list(task.selected_experiments))
    else:
        assert task.experiment_dir is not None
        # The parent validates all historical settings before scheduling work.
        experiment = load_experiment(task.experiment_dir / "setup.py")
        if task.level == "setup":
            analyzer.analyze_setup(experiment, task.experiment_dir)
        elif task.level == "run":
            analyzer.analyze_run(experiment, task.scope)
        elif task.level == "experiment":
            analyzer.analyze_experiment(experiment, task.experiment_dir)
        else:
            raise ValueError(f"Unsupported extension level: {task.level}")


def _write_json_atomic(path: Path, data: JsonDict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(to_jsonable(data), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_existing_analysis(
    study_dir: Path,
    re_setup_path: Path,
    *,
    max_parallel_analyzers: int = 2,
    experiment_names: set[str] | None = None,
    attempt: str = "default",
    revision: str | None = None,
    dry_run: bool = False,
) -> JsonDict:
    """Run an additive plan on completed runs, with independent checkpoints."""
    study_dir = study_dir.resolve()
    re_setup_path = re_setup_path.resolve()
    if (study_dir / ".alice-remote.json").exists():
        raise RuntimeError("Study is marked as remotely active; wait for that call before adding local analysis.")
    if max_parallel_analyzers < 1 or not _SAFE_NAME.fullmatch(attempt):
        raise ValueError("Positive worker count and path-safe attempt name required.")
    plan = load_extension(re_setup_path)
    runner = ExperimentRunner(study_dir)
    discovered = runner.discover_experiments(study_dir)
    if experiment_names is None:
        experiment_dirs = discovered
    else:
        experiment_dirs = [
            path for path in discovered
            if path.name in experiment_names
            or qualified_experiment_name(study_dir, path) in experiment_names
        ]
        found = {
            name for path in experiment_dirs
            for name in (path.name, qualified_experiment_name(study_dir, path))
            if name in experiment_names
        }
        if missing := experiment_names - found:
            raise FileNotFoundError(f"No setup.py found for experiment(s): {', '.join(sorted(missing))}")
    if not experiment_dirs:
        raise ValueError(f"No experiments found in {study_dir}")
    for experiment_dir in experiment_dirs:
        completed_experiment(experiment_dir)
    line_groups: dict[Path, list[Path]] = {}
    for experiment_dir in experiment_dirs:
        line_dir = experiment_dir.parent
        if line_dir != study_dir and (line_dir / "setup.py").is_file():
            line_groups.setdefault(line_dir, []).append(experiment_dir)

    stages: list[tuple[str, list[ExtensionTask]]] = []
    for index, _analyzer in enumerate(plan.setup_analyzers):
        stages.append(("setup", [ExtensionTask("setup", index, path, path) for path in experiment_dirs]))
    for index, _analyzer in enumerate(plan.run_analyzers):
        stages.append(("run", [
            ExtensionTask("run", index, run_dir, experiment_dir)
            for experiment_dir in experiment_dirs
            for run_dir in completed_run_dirs(experiment_dir)
        ]))
    for index, analyzer in enumerate(plan.experiment_analyzers):
        if not getattr(analyzer, "requires_computed_bounds", False):
            stages.append(("experiment", [ExtensionTask("experiment", index, path, path) for path in experiment_dirs]))
    for index, analyzer in enumerate(plan.study_analyzers):
        if getattr(analyzer, "provides_computed_bounds", False):
            stages.append(("study bounds", [ExtensionTask("study", index, study_dir, selected_experiments=tuple(experiment_dirs))]))
    for index, analyzer in enumerate(plan.experiment_analyzers):
        if getattr(analyzer, "requires_computed_bounds", False):
            if not any(getattr(a, "provides_computed_bounds", False) for a in plan.study_analyzers) and not (
                study_dir / "analysis" / "fancy_fitness_scales.json"
            ).is_file():
                raise ValueError("Bound-dependent extension analyzer has no available study bounds.")
            stages.append(("experiment with bounds", [ExtensionTask("experiment", index, path, path) for path in experiment_dirs]))
    for index, _analyzer in enumerate(plan.line_analyzers):
        stages.append(("line", [
            ExtensionTask("line", index, line_dir, selected_experiments=tuple(children))
            for line_dir, children in sorted(line_groups.items())
        ]))
    for index, analyzer in enumerate(plan.study_analyzers):
        if not getattr(analyzer, "provides_computed_bounds", False):
            stages.append(("study", [ExtensionTask("study", index, study_dir, selected_experiments=tuple(experiment_dirs))]))

    fingerprint = hashlib.sha256(
        re_setup_path.read_bytes() + json.dumps(plan.to_json(), sort_keys=True).encode() + (revision or "").encode()
    ).hexdigest()
    progress_path = study_dir / "analysis" / "extension_attempts" / plan.name / attempt / "progress.json"
    summary = {
        "schema": "alice.analysis_extension.v1",
        "name": plan.name,
        "attempt": attempt,
        "re_setup": str(re_setup_path),
        "revision": revision,
        "fingerprint": fingerprint,
        "planned_tasks": sum(len(tasks) for _, tasks in stages),
        "stages": [{"name": name, "tasks": len(tasks)} for name, tasks in stages],
    }
    if dry_run:
        return summary
    if progress_path.exists():
        progress = read_json(progress_path)
        if progress.get("fingerprint") != fingerprint:
            raise ValueError(
                f"Extension attempt changed; use a new --attempt name: {progress_path}"
            )
    else:
        progress = {**summary, "created_at": _timestamp(), "tasks": {}}
        _write_json_atomic(progress_path, progress)

    for stage_name, tasks in stages:
        pending = [task for task in tasks if progress["tasks"].get(task.key(study_dir), {}).get("state") != "complete"]
        if not pending:
            continue
        progress["phase"] = stage_name
        _write_json_atomic(progress_path, progress)
        with ProcessPoolExecutor(max_workers=min(max_parallel_analyzers, len(pending)), initializer=lower_process_priority) as executor:
            futures = {}
            for task in pending:
                key = task.key(study_dir)
                progress["tasks"][key] = {"state": "running", "started_at": _timestamp()}
                futures[executor.submit(execute_extension_task, task, re_setup_path)] = task
            _write_json_atomic(progress_path, progress)
            for future in as_completed(futures):
                task = futures[future]
                key = task.key(study_dir)
                try:
                    future.result()
                except BaseException as error:
                    progress["tasks"][key] = {"state": "failed", "error": str(error), "finished_at": _timestamp()}
                    progress["phase"] = "failed"
                    _write_json_atomic(progress_path, progress)
                    for remaining in futures:
                        remaining.cancel()
                    raise
                progress["tasks"][key] = {"state": "complete", "finished_at": _timestamp()}
                _write_json_atomic(progress_path, progress)
    progress["phase"] = "complete"
    progress["completed_at"] = _timestamp()
    _write_json_atomic(progress_path, progress)
    return {**summary, "progress": str(progress_path), "completed_tasks": len(progress["tasks"])}
