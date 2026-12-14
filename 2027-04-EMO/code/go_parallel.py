#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


def use_project_venv() -> None:
    venv_dir = Path(__file__).resolve().parent / ".venv"
    venv_python = venv_dir / "bin" / "python"
    if venv_python.exists() and Path(sys.prefix).resolve() != venv_dir.resolve():
        os.execv(venv_python, [str(venv_python), *sys.argv])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run configured alice studies with parallel experiment execution "
            "and dependency-aware parallel analysis."
        )
    )
    parser.add_argument(
        "path",
        help=(
            "Study folder containing experiment subdirectories; specify "
            "an explicit path."
        ),
    )
    parser.add_argument(
        "--max-parallel-experiments",
        type=int,
        default=2,
        help="Maximum number of independent experiment folders to execute at once.",
    )
    parser.add_argument(
        "--max-parallel-analyzers",
        type=int,
        default=2,
        help="Maximum number of independent analysis tasks to execute at once.",
    )
    parser.add_argument(
        "--all-studies",
        action="store_true",
        help="Treat path as a folder of study folders and run every study inside it.",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        help=(
            "Limit work to experiment directory names within the selected "
            "study or studies."
        ),
    )
    parser.add_argument(
        "--no-analyzers",
        action="store_true",
        help=(
            "Execute new runs without running configured setup, run, "
            "experiment, or study analyzers."
        ),
    )
    analysis_group = parser.add_mutually_exclusive_group()
    analysis_group.add_argument(
        "--redo-analysis",
        action="store_true",
        help="Recompute all configured setup, run, experiment, and study analysis.",
    )
    analysis_group.add_argument(
        "--redo-exp-analysis",
        action="store_true",
        help="Recompute configured experiment-level and study-level analysis only.",
    )
    analysis_group.add_argument(
        "--redo-setup-analysis",
        action="store_true",
        help=(
            "Recompute configured setup-level analysis only; do not execute "
            "runs or refresh run-derived plots."
        ),
    )
    return parser.parse_args()


def main() -> None:
    use_project_venv()
    from src.runner import ExperimentRunner

    args = parse_args()
    if args.max_parallel_experiments <= 0:
        raise ValueError("--max-parallel-experiments must be positive.")
    if args.max_parallel_analyzers <= 0:
        raise ValueError("--max-parallel-analyzers must be positive.")

    root = Path(args.path)
    if not root.exists():
        raise FileNotFoundError(f"Study path does not exist: {root}")
    runner = ExperimentRunner(root)
    experiment_names = set(args.experiments) if args.experiments else None
    if args.all_studies:
        runner.run_studies_parallel(
            max_parallel_experiments=args.max_parallel_experiments,
            max_parallel_analyzers=args.max_parallel_analyzers,
            run_analyzers=not args.no_analyzers,
            redo_analysis=args.redo_analysis,
            redo_exp_analysis=args.redo_exp_analysis,
            redo_setup_analysis=args.redo_setup_analysis,
            experiment_names=experiment_names,
        )
    else:
        runner.run_study_parallel(
            max_parallel_experiments=args.max_parallel_experiments,
            max_parallel_analyzers=args.max_parallel_analyzers,
            run_analyzers=not args.no_analyzers,
            redo_analysis=args.redo_analysis,
            redo_exp_analysis=args.redo_exp_analysis,
            redo_setup_analysis=args.redo_setup_analysis,
            experiment_names=experiment_names,
        )


if __name__ == "__main__":
    main()
