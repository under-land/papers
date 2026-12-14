from __future__ import annotations

from pathlib import Path

from src.storage import load_status


def completed_run_dirs(experiment_dir: Path) -> list[Path]:
    run_dirs = []
    for run_dir in sorted(experiment_dir.glob("run-*")):
        if not run_dir.is_dir():
            continue
        status = load_status(run_dir)
        if status and status.get("status") == "complete":
            run_dirs.append(run_dir)
    return run_dirs
