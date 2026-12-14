#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone


ARCHIVE_DIR_NAME = "archived"


def use_project_venv() -> None:
    venv_dir = Path(__file__).resolve().parent / ".venv"
    venv_python = venv_dir / "bin" / "python"
    if venv_python.exists() and Path(sys.prefix).resolve() != venv_dir.resolve():
        os.execv(venv_python, [str(venv_python), *sys.argv])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manage alice studies and experiments without running them."
    )
    parser.add_argument(
        "path",
        help="Study folder containing experiment subdirectories, or one experiment folder.",
    )
    parser.add_argument(
        "command",
        choices=("archive-all-runs", "delete-all-runs"),
        help="Management command to run.",
    )
    return parser.parse_args()


def main() -> None:
    use_project_venv()
    args = parse_args()

    root = Path(args.path)
    if not root.exists():
        raise FileNotFoundError(f"Path does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {root}")

    experiment_dirs = discover_experiment_dirs(root)
    if not experiment_dirs:
        raise FileNotFoundError(
            f"No experiment setup.py files found at or directly below: {root}"
        )

    if args.command == "archive-all-runs":
        archive_all_runs(experiment_dirs)
    elif args.command == "delete-all-runs":
        delete_all_runs(experiment_dirs)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


def discover_experiment_dirs(root: Path) -> list[Path]:
    if (root / "setup.py").exists():
        return [root]
    return sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and (path / "setup.py").exists()
    )


def run_dirs(experiment_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in experiment_dir.glob("run-*")
        if path.is_dir() and path.parent == experiment_dir
    )


def archive_all_runs(experiment_dirs: list[Path]) -> None:
    total = 0
    for experiment_dir in experiment_dirs:
        runs = run_dirs(experiment_dir)
        if not runs:
            continue

        archive_dir = experiment_dir / ARCHIVE_DIR_NAME
        archive_dir.mkdir(exist_ok=True)
        for run_dir in runs:
            destination = unique_archive_path(archive_dir, run_dir.name)
            shutil.move(str(run_dir), str(destination))
        print(f"{experiment_dir}: archived {len(runs)} run(s).")
        total += len(runs)

    print(f"Archived {total} run(s).")


def delete_all_runs(experiment_dirs: list[Path]) -> None:
    runs_by_experiment = [
        (experiment_dir, run_dirs(experiment_dir))
        for experiment_dir in experiment_dirs
    ]
    total = sum(len(runs) for _, runs in runs_by_experiment)
    if total == 0:
        print("No run directories found.")
        return

    response = input(f"Delete {total} run(s)? Y/n ")
    if response != "Y":
        print("Aborted.")
        return

    for experiment_dir, runs in runs_by_experiment:
        for run_dir in runs:
            shutil.rmtree(run_dir)
        if runs:
            print(f"{experiment_dir}: deleted {len(runs)} run(s).")

    print(f"Deleted {total} run(s).")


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


def make_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


if __name__ == "__main__":
    main()
