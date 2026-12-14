from __future__ import annotations

import importlib.util
import json
import os
import shutil
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from .experiment import Experiment, RunContext, require_experiment, to_jsonable
from .plotting import refresh_experiment_plots, save_run_progress_plot
from .storage import (
    count_complete_runs,
    count_known_runs,
    load_status,
    mark_incomplete_runs_failed,
    read_json,
    save_run_failure,
    save_run_result,
    save_run_start,
    write_json,
)
from .study import Study, require_study
from .line import ExperimentLine, require_experiment_line
from .remote_lock import require_not_remotely_executing


class ExperimentRunner:
    def __init__(self, path: Path) -> None:
        self.path = path

    def run_study(
        self,
        run_analyzers: bool = True,
        redo_analysis: bool = False,
        redo_exp_analysis: bool = False,
        redo_setup_analysis: bool = False,
        experiment_names: set[str] | None = None,
    ) -> None:
        selected_experiment_dirs = self.select_experiments(
            self.discover_experiments(self.path), experiment_names
        )
        line_groups = prepare_experiment_lines(self.path, selected_experiment_dirs)
        try:
            for experiment_dir in selected_experiment_dirs:
                self.run_experiment_dir(
                    experiment_dir,
                    run_analyzers=run_analyzers,
                    redo_analysis=redo_analysis,
                    redo_exp_analysis=redo_exp_analysis,
                    redo_setup_analysis=redo_setup_analysis,
                    defer_computed_bounds=True,
                )
        finally:
            finalize_experiment_lines(line_groups)
        if run_analyzers and not redo_setup_analysis:
            backfill_computed_run_bounds(selected_experiment_dirs)
            run_study_analyzers(
                self.load_study_setup(self.path),
                self.path,
                selected_experiment_dirs,
            )
            run_line_analyzers(line_groups)

    def run_study_parallel(
        self,
        max_parallel_experiments: int,
        max_parallel_analyzers: int = 2,
        run_analyzers: bool = True,
        redo_analysis: bool = False,
        redo_exp_analysis: bool = False,
        redo_setup_analysis: bool = False,
        experiment_names: set[str] | None = None,
    ) -> None:
        (self.path / ANALYSIS_PROGRESS_FILENAME).unlink(missing_ok=True)
        selected_experiment_dirs = self.select_experiments(
            self.discover_experiments(self.path), experiment_names
        )
        line_groups = prepare_experiment_lines(self.path, selected_experiment_dirs)
        progress = AnalysisProgress(self.path)
        if run_analyzers and not redo_setup_analysis and self.load_study_setup(self.path):
            progress.register(study_analysis_tasks(self.path, selected_experiment_dirs))
        try:
            self.run_experiment_dirs_parallel(
                selected_experiment_dirs,
                max_parallel_experiments=max_parallel_experiments,
                max_parallel_analyzers=max_parallel_analyzers,
                run_analyzers=run_analyzers,
                redo_analysis=redo_analysis,
                redo_exp_analysis=redo_exp_analysis,
                redo_setup_analysis=redo_setup_analysis,
            )
        finally:
            finalize_experiment_lines(line_groups)
        if run_analyzers and not redo_setup_analysis:
            run_analysis_tasks_parallel(
                computed_run_bounds_tasks(selected_experiment_dirs),
                max_parallel_analyzers, AnalysisProgress(self.path), "run bounds backfill",
            )
            run_study_analyzers_parallel(
                self.path,
                selected_experiment_dirs,
                max_parallel_analyzers,
                AnalysisProgress(self.path),
            )
            run_line_analyzers(line_groups)

    def run_studies(
        self,
        run_analyzers: bool = True,
        redo_analysis: bool = False,
        redo_exp_analysis: bool = False,
        redo_setup_analysis: bool = False,
        experiment_names: set[str] | None = None,
    ) -> None:
        study_dirs = self.discover_studies(self.path)
        experiment_dirs = [
            experiment_dir
            for study_dir in study_dirs
            for experiment_dir in self.discover_experiments(study_dir)
        ]
        selected_experiment_dirs = self.select_experiments(
            experiment_dirs, experiment_names
        )
        line_groups: dict[Path, tuple[ExperimentLine, list[Path]]] = {}
        for study_dir in study_dirs:
            selected = [
                path for path in selected_experiment_dirs if study_dir in path.parents
            ]
            line_groups.update(prepare_experiment_lines(study_dir, selected))
        try:
            for experiment_dir in selected_experiment_dirs:
                self.run_experiment_dir(
                    experiment_dir,
                    run_analyzers=run_analyzers,
                    redo_analysis=redo_analysis,
                    redo_exp_analysis=redo_exp_analysis,
                    redo_setup_analysis=redo_setup_analysis,
                    defer_computed_bounds=True,
                )
        finally:
            finalize_experiment_lines(line_groups)
        if run_analyzers and not redo_setup_analysis:
            backfill_computed_run_bounds(selected_experiment_dirs)
            for study_dir in study_dirs:
                selected = self.select_experiments(
                    self.discover_experiments(study_dir),
                    experiment_names,
                )
                run_study_analyzers(
                    self.load_study_setup(study_dir),
                    study_dir,
                    selected,
                )
            run_line_analyzers(line_groups)

    def run_studies_parallel(
        self,
        max_parallel_experiments: int,
        max_parallel_analyzers: int = 2,
        run_analyzers: bool = True,
        redo_analysis: bool = False,
        redo_exp_analysis: bool = False,
        redo_setup_analysis: bool = False,
        experiment_names: set[str] | None = None,
    ) -> None:
        (self.path / ANALYSIS_PROGRESS_FILENAME).unlink(missing_ok=True)
        study_dirs = self.discover_studies(self.path)
        experiment_dirs = [
            experiment_dir
            for study_dir in study_dirs
            for experiment_dir in self.discover_experiments(study_dir)
        ]
        selected_experiment_dirs = self.select_experiments(
            experiment_dirs,
            experiment_names,
        )
        line_groups: dict[Path, tuple[ExperimentLine, list[Path]]] = {}
        for study_dir in study_dirs:
            selected = [
                path for path in selected_experiment_dirs if study_dir in path.parents
            ]
            line_groups.update(prepare_experiment_lines(study_dir, selected))
        progress = AnalysisProgress(self.path)
        if run_analyzers and not redo_setup_analysis:
            for study_dir in study_dirs:
                selected = self.select_experiments(
                    self.discover_experiments(study_dir), experiment_names
                )
                if self.load_study_setup(study_dir):
                    progress.register(study_analysis_tasks(study_dir, selected))
        try:
            self.run_experiment_dirs_parallel(
                selected_experiment_dirs,
                max_parallel_experiments=max_parallel_experiments,
                max_parallel_analyzers=max_parallel_analyzers,
                run_analyzers=run_analyzers,
                redo_analysis=redo_analysis,
                redo_exp_analysis=redo_exp_analysis,
                redo_setup_analysis=redo_setup_analysis,
            )
        finally:
            finalize_experiment_lines(line_groups)
        if run_analyzers and not redo_setup_analysis:
            run_analysis_tasks_parallel(
                computed_run_bounds_tasks(selected_experiment_dirs),
                max_parallel_analyzers, AnalysisProgress(self.path), "run bounds backfill",
            )
            for study_dir in study_dirs:
                selected = self.select_experiments(
                    self.discover_experiments(study_dir),
                    experiment_names,
                )
                run_study_analyzers_parallel(
                    study_dir,
                    selected,
                    max_parallel_analyzers,
                    AnalysisProgress(self.path),
                )
            run_line_analyzers(line_groups)

    def run_setup_analysis(self, experiment_names: set[str] | None = None) -> None:
        for experiment_dir in self.select_experiments(
            self.discover_experiments(self.path), experiment_names
        ):
            experiment = load_experiment(experiment_dir / "setup.py")
            run_setup_analyzers(experiment, experiment_dir)

    def run_studies_setup_analysis(
        self, experiment_names: set[str] | None = None
    ) -> None:
        experiment_dirs = [
            experiment_dir
            for study_dir in self.discover_studies(self.path)
            for experiment_dir in self.discover_experiments(study_dir)
        ]
        for experiment_dir in self.select_experiments(
            experiment_dirs, experiment_names
        ):
            experiment = load_experiment(experiment_dir / "setup.py")
            run_setup_analyzers(experiment, experiment_dir)

    def refresh_study_plots(self, experiment_names: set[str] | None = None) -> None:
        for experiment_dir in self.select_experiments(
            self.discover_experiments(self.path), experiment_names
        ):
            refresh_experiment_plots(experiment_dir)

    def refresh_studies_plots(self, experiment_names: set[str] | None = None) -> None:
        experiment_dirs = [
            experiment_dir
            for study_dir in self.discover_studies(self.path)
            for experiment_dir in self.discover_experiments(study_dir)
        ]
        for experiment_dir in self.select_experiments(
            experiment_dirs, experiment_names
        ):
            refresh_experiment_plots(experiment_dir)

    def discover_studies(self, root: Path) -> list[Path]:
        return sorted(path for path in root.iterdir() if path.is_dir())

    def discover_experiments(self, study_dir: Path) -> list[Path]:
        experiments = []
        for path in sorted(study_dir.iterdir()):
            if not path.is_dir() or not (path / "setup.py").exists():
                continue
            children = sorted(
                child for child in path.iterdir()
                if child.is_dir() and (child / "setup.py").exists()
            )
            experiments.extend(children or [path])
        if experiments:
            return experiments
        if (study_dir / "setup.py").is_file():
            return [study_dir]
        return []

    def load_study_setup(self, study_dir: Path) -> Study | None:
        setup_path = study_dir / "setup.py"
        if not setup_path.exists():
            return None
        if not any(
            path.is_dir() and (path / "setup.py").exists()
            for path in study_dir.iterdir()
        ):
            return None
        return load_study(setup_path)

    def select_experiments(
        self, experiment_dirs: list[Path], experiment_names: set[str] | None
    ) -> list[Path]:
        if experiment_names is None:
            selected = experiment_dirs
        else:
            selected = [
                experiment_dir
                for experiment_dir in experiment_dirs
                if (
                    experiment_dir.name in experiment_names
                    or qualified_experiment_name(self.path, experiment_dir) in experiment_names
                )
            ]
            found_names = {
                name
                for experiment_dir in selected
                for name in (
                    experiment_dir.name,
                    qualified_experiment_name(self.path, experiment_dir),
                )
                if name in experiment_names
            }
            missing_names = sorted(experiment_names - found_names)
            if missing_names:
                missing = ", ".join(missing_names)
                raise FileNotFoundError(f"No setup.py found for experiment(s): {missing}")
        require_not_remotely_executing(self.path, *selected)
        return selected

    def run_experiment_dir(
        self,
        experiment_dir: Path,
        run_analyzers: bool = True,
        redo_analysis: bool = False,
        redo_exp_analysis: bool = False,
        redo_setup_analysis: bool = False,
        defer_computed_bounds: bool = False,
    ) -> None:
        experiment = load_experiment(experiment_dir / "setup.py")
        if redo_setup_analysis:
            run_setup_analyzers(experiment, experiment_dir)
            return

        archive_mismatched_runs(experiment, experiment_dir)
        mark_incomplete_runs_failed(experiment_dir)
        new_run_dirs: list[Path] = []
        if redo_analysis or (
            run_analyzers
            and count_complete_runs(experiment_dir) < experiment.target_runs
        ):
            run_setup_analyzers(experiment, experiment_dir)

        while count_complete_runs(experiment_dir) < experiment.target_runs:
            run_index = count_known_runs(experiment_dir)
            run_id = make_run_id()
            seed = experiment.seed_for_run(run_index)
            run_dir = experiment_dir / f"run-{run_id}"
            context = RunContext(
                run_id=run_id,
                run_index=run_index,
                seed=seed,
                run_dir=run_dir,
                rng=np.random.default_rng(seed),
                shared_inputs=shared_inputs_for_run(experiment_dir, run_index),
            )

            save_run_start(experiment, context, setup_path=experiment_dir / "setup.py")
            try:
                result = experiment.run(context)
            except BaseException as error:
                save_run_failure(context, error)
                raise
            save_run_result(context, result)
            save_run_progress_plot(run_dir)
            new_run_dirs.append(run_dir)

        refresh_experiment_plots(experiment_dir)
        if redo_analysis:
            run_experiment_analyzers(
                experiment, experiment_dir,
                include_bound_dependent=not defer_computed_bounds,
            )
        elif redo_exp_analysis:
            run_experiment_analyzers(
                experiment,
                experiment_dir,
                include_run_analyzers=False,
                include_bound_dependent=not defer_computed_bounds,
            )
        elif run_analyzers and new_run_dirs:
            run_experiment_analyzers(
                experiment,
                experiment_dir,
                run_dirs=new_run_dirs,
                include_bound_dependent=not defer_computed_bounds,
            )

    def run_experiment_dirs_parallel(
        self,
        experiment_dirs: list[Path],
        max_parallel_experiments: int,
        max_parallel_analyzers: int = 2,
        run_analyzers: bool = True,
        redo_analysis: bool = False,
        redo_exp_analysis: bool = False,
        redo_setup_analysis: bool = False,
    ) -> None:
        if max_parallel_experiments <= 0:
            raise ValueError("max_parallel_experiments must be positive.")
        if max_parallel_analyzers <= 0:
            raise ValueError("max_parallel_analyzers must be positive.")
        progress = AnalysisProgress(self.path)

        if redo_setup_analysis:
            run_analysis_tasks_parallel(
                setup_analysis_tasks(experiment_dirs),
                max_parallel_analyzers,
                progress,
                "setup analyzers",
            )
            return

        for experiment_dir in experiment_dirs:
            experiment = load_experiment(experiment_dir / "setup.py")
            progress.set_run_target(experiment_dir, experiment.target_runs)
            archive_mismatched_runs(experiment, experiment_dir)
            mark_incomplete_runs_failed(experiment_dir)

        setup_dirs = [
            experiment_dir
            for experiment_dir in experiment_dirs
            if redo_analysis
            or (
                run_analyzers
                and count_complete_runs(experiment_dir)
                < load_experiment(experiment_dir / "setup.py").target_runs
            )
        ]
        setup_tasks = setup_analysis_tasks(setup_dirs)
        progress.register(setup_tasks)

        for experiment_dir in experiment_dirs:
            experiment = load_experiment(experiment_dir / "setup.py")
            complete_runs = count_complete_runs(experiment_dir)
            missing_runs = max(0, experiment.target_runs - complete_runs)
            if redo_analysis:
                progress.plan_run_analyzers(experiment_dir, experiment.target_runs)
                progress.register(experiment_analysis_tasks(experiment_dir))
            elif redo_exp_analysis:
                progress.register(experiment_analysis_tasks(experiment_dir))
            elif run_analyzers and missing_runs:
                progress.plan_run_analyzers(experiment_dir, missing_runs)
                progress.register(experiment_analysis_tasks(experiment_dir))

        run_analysis_tasks_parallel(
            setup_tasks, max_parallel_analyzers, progress, "setup analyzers"
        )

        pending_dirs = [
            experiment_dir
            for experiment_dir in experiment_dirs
            if count_complete_runs(experiment_dir)
            < load_experiment(experiment_dir / "setup.py").target_runs
        ]
        new_run_dirs_by_experiment: dict[Path, list[Path]] = {
            experiment_dir: [] for experiment_dir in experiment_dirs
        }
        worker_count = min(max_parallel_experiments, max(1, len(pending_dirs)))
        if pending_dirs:
            progress.set_phase("experiment runs")
            with ProcessPoolExecutor(
                max_workers=worker_count,
                initializer=lower_process_priority,
            ) as executor:
                futures = {
                    executor.submit(
                        run_missing_runs_for_experiment_dir,
                        experiment_dir,
                    ): experiment_dir
                    for experiment_dir in pending_dirs
                }
                for future in as_completed(futures):
                    experiment_dir = futures[future]
                    new_run_dirs = [Path(path) for path in future.result()]
                    new_run_dirs_by_experiment[experiment_dir] = new_run_dirs
                    print(
                        f"{experiment_dir}: completed {len(new_run_dirs)} "
                        "new run(s)."
                    )

        run_tasks: list[AnalysisTask] = []
        experiment_tasks: list[AnalysisTask] = []
        for experiment_dir in experiment_dirs:
            experiment = load_experiment(experiment_dir / "setup.py")
            new_run_dirs = new_run_dirs_by_experiment[experiment_dir]
            for run_dir in new_run_dirs:
                save_run_progress_plot(run_dir)
            refresh_experiment_plots(experiment_dir)
            if redo_analysis:
                selected_runs = completed_run_dirs(experiment_dir)
                run_tasks.extend(run_analysis_tasks(experiment_dir, selected_runs))
                experiment_tasks.extend(experiment_analysis_tasks(experiment_dir, bound_dependent=False))
            elif redo_exp_analysis:
                experiment_tasks.extend(experiment_analysis_tasks(experiment_dir, bound_dependent=False))
            elif run_analyzers and new_run_dirs:
                run_tasks.extend(run_analysis_tasks(experiment_dir, new_run_dirs))
                experiment_tasks.extend(experiment_analysis_tasks(experiment_dir, bound_dependent=False))

        # Experiment analysis may consume run-analysis output, so the stages are
        # parallel internally but retain their dependency order.
        run_analysis_tasks_parallel(
            run_tasks, max_parallel_analyzers, progress, "run analyzers"
        )
        run_analysis_tasks_parallel(
            experiment_tasks,
            max_parallel_analyzers,
            progress,
            "experiment analyzers",
        )


ANALYSIS_PROGRESS_FILENAME = ".alice-analysis-progress.json"


@dataclass(frozen=True)
class AnalysisTask:
    kind: str
    study_dir: Path
    experiment_dir: Path | None
    run_dir: Path | None
    analyzer_index: int
    analyzer_name: str
    selected_experiment_dirs: tuple[Path, ...] = ()

    @property
    def key(self) -> str:
        experiment = self.experiment_dir.name if self.experiment_dir else "-"
        run = self.run_dir.name if self.run_dir else "-"
        return (
            f"{self.study_dir.name}/{experiment}/{run}/"
            f"{self.kind}/{self.analyzer_index}"
        )

    @property
    def dependency_key(self) -> str:
        if self.kind == "study":
            return self.key
        if self.kind == "run" and self.run_dir is not None:
            return str(self.run_dir)
        if self.experiment_dir is not None:
            return str(self.experiment_dir)
        return str(self.study_dir)

    def progress_record(self) -> dict[str, Any]:
        return {
            "id": self.key,
            "scope": self.kind,
            "study": self.study_dir.name,
            "experiment": self.experiment_dir.name if self.experiment_dir else None,
            "run": self.run_dir.name if self.run_dir else None,
            "analyzer": self.analyzer_name,
            "state": "pending",
        }


class AnalysisProgress:
    """Parent-process-owned, atomic status journal for analysis tasks."""

    def __init__(self, root: Path) -> None:
        self.path = root / ANALYSIS_PROGRESS_FILENAME
        self.tasks: dict[str, dict[str, Any]] = {}
        self.run_targets: dict[str, int] = {}
        self.phase = "planning analysis"
        try:
            existing = json.loads(self.path.read_text(encoding="utf-8"))
            self.tasks = {task["id"]: task for task in existing.get("tasks", [])}
            self.run_targets = {
                str(name): int(target)
                for name, target in existing.get("run_targets", {}).items()
            }
            self.phase = str(existing.get("phase", self.phase))
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def register(self, tasks: list[AnalysisTask]) -> None:
        for task in tasks:
            if task.kind == "run":
                placeholder = next(
                    (
                        key
                        for key, record in self.tasks.items()
                        if record.get("planned")
                        and record.get("state") == "pending"
                        and record.get("study") == task.study_dir.name
                        and record.get("experiment") == task.experiment_dir.name
                        and record.get("analyzer_index") == task.analyzer_index
                    ),
                    None,
                )
                if placeholder is not None:
                    self.tasks.pop(placeholder)
            self.tasks.setdefault(task.key, task.progress_record())
        if tasks:
            self.write()

    def plan_run_analyzers(self, experiment_dir: Path, run_count: int) -> None:
        experiment = load_experiment(experiment_dir / "setup.py")
        for run_index in range(run_count):
            for analyzer_index, analyzer in enumerate(experiment.run_analyzers):
                identifier = (
                    f"{experiment_dir.parent.name}/{experiment_dir.name}/"
                    f"planned-{run_index}/run/{analyzer_index}"
                )
                self.tasks.setdefault(
                    identifier,
                    {
                        "id": identifier,
                        "scope": "run",
                        "study": experiment_dir.parent.name,
                        "experiment": experiment_dir.name,
                        "run": f"planned-{run_index + 1}",
                        "analyzer": analyzer_name(analyzer),
                        "analyzer_index": analyzer_index,
                        "state": "pending",
                        "planned": True,
                    },
                )
        if run_count and experiment.run_analyzers:
            self.write()

    def set_state(
        self, task: AnalysisTask, state: str, error: str | None = None
    ) -> None:
        record = self.tasks.setdefault(task.key, task.progress_record())
        record["state"] = state
        if error is not None:
            record["error"] = error
        self.write()

    def set_phase(self, phase: str) -> None:
        self.phase = phase
        self.write()

    def set_run_target(self, experiment_dir: Path, target: int) -> None:
        self.run_targets[experiment_dir.name] = target
        self.write()

    def write(self) -> None:
        payload = {
            "schema_version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "phase": self.phase,
            "run_targets": self.run_targets,
            "tasks": list(self.tasks.values()),
        }
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, self.path)


def analyzer_name(analyzer: Any) -> str:
    return str(getattr(analyzer, "name", type(analyzer).__name__))


def setup_analyzers(experiment: Experiment) -> list[Any]:
    analyzers = list(experiment.setup_analyzers)
    analyzers.extend(
        analyzer
        for analyzer in experiment.experiment_analyzers
        if getattr(analyzer, "level", None) == "setup"
    )
    return analyzers


def setup_analysis_tasks(experiment_dirs: list[Path]) -> list[AnalysisTask]:
    tasks = []
    for experiment_dir in experiment_dirs:
        experiment = load_experiment(experiment_dir / "setup.py")
        for index, analyzer in enumerate(setup_analyzers(experiment)):
            tasks.append(
                AnalysisTask(
                    "setup",
                    experiment_dir.parent,
                    experiment_dir,
                    None,
                    index,
                    analyzer_name(analyzer),
                )
            )
    return tasks


def run_analysis_tasks(
    experiment_dir: Path, run_dirs: list[Path]
) -> list[AnalysisTask]:
    experiment = load_experiment(experiment_dir / "setup.py")
    return [
        AnalysisTask(
            "run",
            experiment_dir.parent,
            experiment_dir,
            run_dir,
            index,
            analyzer_name(analyzer),
        )
        for run_dir in run_dirs
        for index, analyzer in enumerate(experiment.run_analyzers)
    ]


def experiment_analysis_tasks(
    experiment_dir: Path, bound_dependent: bool | None = None
) -> list[AnalysisTask]:
    experiment = load_experiment(experiment_dir / "setup.py")
    analyzers = [
        analyzer
        for analyzer in experiment.experiment_analyzers
        if getattr(analyzer, "level", None) == "experiment"
    ]
    return [
        AnalysisTask(
            "experiment",
            experiment_dir.parent,
            experiment_dir,
            None,
            index,
            analyzer_name(analyzer),
        )
        for index, analyzer in enumerate(analyzers)
        if bound_dependent is None or bool(getattr(analyzer, "requires_computed_bounds", False)) == bound_dependent
    ]


def computed_run_bounds_tasks(experiment_dirs: list[Path]) -> list[AnalysisTask]:
    """Select only absent run-bound artifacts, including pre-upgrade runs."""
    tasks = []
    for experiment_dir in experiment_dirs:
        experiment = load_experiment(experiment_dir / "setup.py")
        for index, analyzer in enumerate(experiment.run_analyzers):
            if not getattr(analyzer, "provides_computed_bounds", False):
                continue
            for run_dir in completed_run_dirs(experiment_dir):
                output = run_dir / "analysis" / analyzer.output_filename
                if not output.is_file():
                    tasks.append(AnalysisTask(
                        "run", experiment_dir.parent, experiment_dir, run_dir,
                        index, analyzer_name(analyzer),
                    ))
    return tasks


def backfill_computed_run_bounds(experiment_dirs: list[Path]) -> None:
    for task in computed_run_bounds_tasks(experiment_dirs):
        execute_analysis_task(task)


def study_analysis_tasks(
    study_dir: Path, experiment_dirs: list[Path]
) -> list[AnalysisTask]:
    study = load_study(study_dir / "setup.py")
    analyzers = [a for a in study.analyzers if getattr(a, "level", None) == "study"]
    return [
        AnalysisTask(
            "study",
            study_dir,
            None,
            None,
            index,
            analyzer_name(analyzer),
            tuple(experiment_dirs),
        )
        for index, analyzer in enumerate(analyzers)
    ]


def execute_analysis_task(task: AnalysisTask) -> None:
    if task.kind == "study":
        study = load_study(task.study_dir / "setup.py")
        analyzers = [a for a in study.analyzers if getattr(a, "level", None) == "study"]
        analyzers[task.analyzer_index].analyze_study(
            task.study_dir, list(task.selected_experiment_dirs)
        )
        return

    assert task.experiment_dir is not None
    experiment = load_experiment(task.experiment_dir / "setup.py")
    if task.kind == "setup":
        setup_analyzers(experiment)[task.analyzer_index].analyze_setup(
            experiment, task.experiment_dir
        )
    elif task.kind == "run":
        assert task.run_dir is not None
        experiment.run_analyzers[task.analyzer_index].analyze_run(
            experiment, task.run_dir
        )
    elif task.kind == "experiment":
        analyzers = [
            a for a in experiment.experiment_analyzers
            if getattr(a, "level", None) == "experiment"
        ]
        analyzers[task.analyzer_index].analyze_experiment(
            experiment, task.experiment_dir
        )
    else:
        raise ValueError(f"Unknown analysis task kind: {task.kind}")


def run_analysis_tasks_parallel(
    tasks: list[AnalysisTask],
    max_workers: int,
    progress: AnalysisProgress,
    phase: str = "analysis",
) -> None:
    if not tasks:
        return
    progress.set_phase(phase)
    progress.register(tasks)
    pending = list(tasks)
    active_keys: set[str] = set()
    worker_count = min(max_workers, len(tasks))
    with ProcessPoolExecutor(
        max_workers=worker_count, initializer=lower_process_priority
    ) as executor:
        futures: dict[Any, AnalysisTask] = {}
        while pending or futures:
            index = 0
            while len(futures) < worker_count and index < len(pending):
                task = pending[index]
                if task.dependency_key in active_keys:
                    index += 1
                    continue
                pending.pop(index)
                active_keys.add(task.dependency_key)
                progress.set_state(task, "running")
                futures[executor.submit(execute_analysis_task, task)] = task
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                task = futures.pop(future)
                active_keys.remove(task.dependency_key)
                try:
                    future.result()
                except BaseException as error:
                    progress.set_state(task, "failed", str(error))
                    for remaining in futures:
                        remaining.cancel()
                    raise
                progress.set_state(task, "complete")


def run_study_analyzers_parallel(
    study_dir: Path,
    experiment_dirs: list[Path],
    max_workers: int,
    progress: AnalysisProgress,
) -> None:
    if (
        not (study_dir / "setup.py").exists()
        or not experiment_dirs
        or not any(
            path.is_dir() and (path / "setup.py").exists()
            for path in study_dir.iterdir()
        )
    ):
        return
    tasks = study_analysis_tasks(study_dir, experiment_dirs)
    study = load_study(study_dir / "setup.py")
    study_analyzers = [a for a in study.analyzers if getattr(a, "level", None) == "study"]
    providers = [
        task for task in tasks
        if getattr(study_analyzers[task.analyzer_index], "provides_computed_bounds", False)
    ]
    dependent = [
        task for experiment_dir in experiment_dirs
        for task in experiment_analysis_tasks(experiment_dir, bound_dependent=True)
    ]
    if dependent and not providers:
        raise ValueError("Bound-dependent analyzers require a study bounds analyzer")
    run_analysis_tasks_parallel(providers, max_workers, progress, "study bounds")
    run_analysis_tasks_parallel(dependent, max_workers, progress, "bound-dependent analyzers")
    run_analysis_tasks_parallel(
        [task for task in tasks if task not in providers],
        max_workers, progress, "study analyzers",
    )


def make_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def lower_process_priority(niceness: int = 10) -> None:
    try:
        os.nice(niceness)
    except (AttributeError, OSError):
        pass


def qualified_experiment_name(study_dir: Path, experiment_dir: Path) -> str:
    try:
        return str(experiment_dir.relative_to(study_dir))
    except ValueError:
        return experiment_dir.name


def experiment_line_dir(experiment_dir: Path) -> Path | None:
    parent = experiment_dir.parent
    setup_path = parent / "setup.py"
    if not setup_path.is_file():
        return None
    if not any(
        child.is_dir() and (child / "setup.py").is_file()
        for child in parent.iterdir()
    ):
        return None
    try:
        load_experiment_line(setup_path)
    except (TypeError, AttributeError):
        return None
    return parent


def prepare_experiment_lines(
    study_dir: Path, experiment_dirs: list[Path]
) -> dict[Path, tuple[ExperimentLine, list[Path]]]:
    groups: dict[Path, list[Path]] = {}
    for experiment_dir in experiment_dirs:
        line_dir = experiment_line_dir(experiment_dir)
        if line_dir is not None:
            groups.setdefault(line_dir, []).append(experiment_dir)
    prepared = {}
    for line_dir, children in groups.items():
        line = load_experiment_line(line_dir / "setup.py")
        line.prepare(line_dir, children)
        shared_root = line_dir / ".alice-line"
        shared_root.mkdir(parents=True, exist_ok=True)
        write_json(shared_root / "line.json", line.to_json())
        for run_index in range(line.target_runs):
            path = shared_root / f"run-{run_index:04d}" / "shared_inputs.json"
            expected = line.shared_inputs_for_run(run_index)
            if path.is_file():
                existing = read_json(path)
                if existing != expected:
                    raise ValueError(
                        f"Shared inputs changed for {line_dir.name} run {run_index}; "
                        "archive or remove incompatible line artifacts first."
                    )
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json(path, expected)
        prepared[line_dir] = (line, sorted(children))
    return prepared


def shared_inputs_for_run(experiment_dir: Path, run_index: int) -> dict[str, Any]:
    line_dir = experiment_line_dir(experiment_dir)
    if line_dir is None:
        return {}
    path = line_dir / ".alice-line" / f"run-{run_index:04d}" / "shared_inputs.json"
    if not path.is_file():
        raise FileNotFoundError(f"Line shared inputs were not prepared: {path}")
    return read_json(path)


def run_line_analyzers(
    groups: dict[Path, tuple[ExperimentLine, list[Path]]]
) -> None:
    for line_dir, (line, children) in groups.items():
        for analyzer in line.analyzers:
            if getattr(analyzer, "level", None) == "line":
                analyzer.analyze_line(line_dir, children)


def finalize_experiment_lines(
    groups: dict[Path, tuple[ExperimentLine, list[Path]]]
) -> None:
    for line_dir, (line, children) in groups.items():
        line.finalize(line_dir, children)


def run_missing_runs_for_experiment_dir(experiment_dir: Path) -> list[str]:
    experiment = load_experiment(experiment_dir / "setup.py")
    new_run_dirs: list[Path] = []
    while count_complete_runs(experiment_dir) < experiment.target_runs:
        run_index = count_known_runs(experiment_dir)
        run_id = make_run_id()
        seed = experiment.seed_for_run(run_index)
        run_dir = experiment_dir / f"run-{run_id}"
        context = RunContext(
            run_id=run_id,
            run_index=run_index,
            seed=seed,
            run_dir=run_dir,
            rng=np.random.default_rng(seed),
            shared_inputs=shared_inputs_for_run(experiment_dir, run_index),
        )
        save_run_start(experiment, context, setup_path=experiment_dir / "setup.py")
        try:
            result = experiment.run(context)
        except BaseException as error:
            save_run_failure(context, error)
            raise
        save_run_result(context, result)
        new_run_dirs.append(run_dir)
    return [str(path) for path in new_run_dirs]


def archive_mismatched_runs(experiment: Experiment, experiment_dir: Path) -> None:
    current_settings = comparable_experiment_settings(experiment.to_json())
    archive_dir = experiment_dir / "archived"
    moved = 0

    for run_dir in sorted(experiment_dir.glob("run-*")):
        if not run_dir.is_dir():
            continue
        if run_matches_settings(run_dir, current_settings):
            continue
        archive_dir.mkdir(exist_ok=True)
        shutil.move(str(run_dir), str(unique_archive_path(archive_dir, run_dir.name)))
        moved += 1

    if moved:
        print(
            f"{experiment_dir}: archived {moved} run(s) whose settings do not "
            "match the current setup.py."
        )


def run_matches_settings(run_dir: Path, current_settings: Any) -> bool:
    experiment_path = run_dir / "experiment.json"
    if not experiment_path.exists():
        return False
    try:
        saved_settings = comparable_experiment_settings(read_json(experiment_path))
    except (OSError, ValueError):
        return False
    return saved_settings == current_settings


def comparable_experiment_settings(settings: Any) -> Any:
    comparable = to_jsonable(settings)
    if isinstance(comparable, dict):
        comparable = dict(comparable)
        comparable.pop("target_runs", None)
        comparable.pop("run_analyzers", None)
        comparable.pop("experiment_analyzers", None)
        comparable.pop("setup_analyzers", None)
    return comparable


def unique_archive_path(archive_dir: Path, run_name: str) -> Path:
    destination = archive_dir / run_name
    if not destination.exists():
        return destination

    timestamp = make_run_id()
    counter = 1
    while True:
        destination = archive_dir / f"{run_name}-archived-{timestamp}-{counter}"
        if not destination.exists():
            return destination
        counter += 1


def load_experiment(setup_path: Path) -> Experiment:
    module = load_module_from_path(setup_path)
    setup = getattr(module, "setup", None)
    if setup is None or not callable(setup):
        raise AttributeError(f"{setup_path} must define a callable setup() function.")
    return require_experiment(setup())


def load_study(setup_path: Path) -> Study:
    module = load_module_from_path(setup_path)
    setup = getattr(module, "setup", None)
    if setup is None or not callable(setup):
        raise AttributeError(f"{setup_path} must define a callable setup() function.")
    return require_study(setup())


def load_experiment_line(setup_path: Path) -> ExperimentLine:
    module = load_module_from_path(setup_path)
    setup = getattr(module, "setup", None)
    if setup is None or not callable(setup):
        raise AttributeError(f"{setup_path} must define a callable setup() function.")
    return require_experiment_line(setup())


def load_module_from_path(path: Path) -> ModuleType:
    module_name = f"alice_setup_{abs(hash(path.resolve()))}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load setup module from {path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_experiment_analyzers(
    experiment: Experiment,
    experiment_dir: Path,
    run_dirs: list[Path] | None = None,
    include_run_analyzers: bool = True,
    include_bound_dependent: bool = True,
) -> None:
    if include_run_analyzers:
        selected_run_dirs = (
            completed_run_dirs(experiment_dir) if run_dirs is None else run_dirs
        )
        for analyzer in experiment.run_analyzers:
            for run_dir in selected_run_dirs:
                analyzer.analyze_run(experiment, run_dir)
    for analyzer in experiment.experiment_analyzers:
        if getattr(analyzer, "level", None) != "experiment":
            continue
        if getattr(analyzer, "requires_computed_bounds", False) and not include_bound_dependent:
            continue
        analyzer.analyze_experiment(experiment, experiment_dir)


def run_setup_analyzers(experiment: Experiment, experiment_dir: Path) -> None:
    setup_analyzers = list(experiment.setup_analyzers)
    setup_analyzers.extend(
        analyzer
        for analyzer in experiment.experiment_analyzers
        if getattr(analyzer, "level", None) == "setup"
    )
    for analyzer in setup_analyzers:
        analyzer.analyze_setup(experiment, experiment_dir)


def run_study_analyzers(
    study: Study | None,
    study_dir: Path,
    experiment_dirs: list[Path],
) -> None:
    if study is None:
        return
    providers = [
        analyzer for analyzer in study.analyzers
        if getattr(analyzer, "level", None) == "study"
        and getattr(analyzer, "provides_computed_bounds", False)
    ]
    dependent = [
        (experiment_dir, analyzer)
        for experiment_dir in experiment_dirs
        for analyzer in load_experiment(experiment_dir / "setup.py").experiment_analyzers
        if getattr(analyzer, "requires_computed_bounds", False)
    ]
    if dependent and not providers:
        raise ValueError("Bound-dependent analyzers require a study bounds analyzer")
    for analyzer in providers:
        analyzer.analyze_study(study_dir, experiment_dirs)
    for experiment_dir, analyzer in dependent:
        analyzer.analyze_experiment(load_experiment(experiment_dir / "setup.py"), experiment_dir)
    for analyzer in study.analyzers:
        if getattr(analyzer, "level", None) != "study":
            continue
        if analyzer in providers:
            continue
        analyzer.analyze_study(study_dir, experiment_dirs)


def completed_run_dirs(experiment_dir: Path) -> list[Path]:
    run_dirs = []
    for run_dir in sorted(experiment_dir.glob("run-*")):
        if not run_dir.is_dir():
            continue
        status = load_status(run_dir)
        if status and status.get("status") == "complete":
            run_dirs.append(run_dir)
    return run_dirs
