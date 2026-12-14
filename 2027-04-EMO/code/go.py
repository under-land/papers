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
        description="Run configured alice experiments."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help=(
            "Experiment folder or study folder containing experiment "
            "subdirectories. Specify a study or experiment path explicitly."
        ),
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
        "--plots-only",
        action="store_true",
        help="Do not execute runs; only refresh run and experiment overview PNGs.",
    )
    parser.add_argument(
        "--no-analyzers",
        action="store_true",
        help="Execute new runs without running configured setup, run, or experiment analyzers.",
    )
    analysis_group = parser.add_mutually_exclusive_group()
    analysis_group.add_argument(
        "--redo-analysis",
        action="store_true",
        help="Recompute all configured setup, run, and experiment analysis.",
    )
    analysis_group.add_argument(
        "--redo-exp-analysis",
        action="store_true",
        help="Recompute configured experiment-level analysis only.",
    )
    analysis_group.add_argument(
        "--redo-setup-analysis",
        action="store_true",
        help=(
            "Recompute configured setup-level analysis only; do not execute "
            "runs, archive runs, mark runs failed, or refresh run-derived plots."
        ),
    )
    parser.add_argument(
        "--list-problems",
        action="store_true",
        help="Print all available problem classes and exit.",
    )
    parser.add_argument(
        "--list-solvers",
        action="store_true",
        help="Print all available solver classes and exit.",
    )
    args = parser.parse_args()
    if args.path is None and not (args.list_problems or args.list_solvers):
        parser.error("Specify an experiment or study path, such as exp/emo_study_adv2_2/.")
    return args


def main() -> None:
    use_project_venv()
    from src.runner import ExperimentRunner

    args = parse_args()
    if args.list_problems:
        print_available_problems()
        return
    if args.list_solvers:
        print_available_solvers()
        return

    root = Path(args.path)
    if not root.exists():
        raise FileNotFoundError(f"Experiment path does not exist: {root}")
    runner = ExperimentRunner(root)
    experiment_names = set(args.experiments) if args.experiments else None
    if args.plots_only:
        if args.all_studies:
            runner.refresh_studies_plots(experiment_names=experiment_names)
        else:
            runner.refresh_study_plots(experiment_names=experiment_names)
    elif args.redo_setup_analysis:
        if args.all_studies:
            runner.run_studies_setup_analysis(experiment_names=experiment_names)
        else:
            runner.run_setup_analysis(experiment_names=experiment_names)
    else:
        if args.all_studies:
            runner.run_studies(
                run_analyzers=not args.no_analyzers,
                redo_analysis=args.redo_analysis,
                redo_exp_analysis=args.redo_exp_analysis,
                redo_setup_analysis=args.redo_setup_analysis,
                experiment_names=experiment_names,
            )
        else:
            runner.run_study(
                run_analyzers=not args.no_analyzers,
                redo_analysis=args.redo_analysis,
                redo_exp_analysis=args.redo_exp_analysis,
                redo_setup_analysis=args.redo_setup_analysis,
                experiment_names=experiment_names,
            )


def print_available_problems() -> None:
    from src.problems import available_problems

    for problem in available_problems():
        direction = "min" if problem.minimize else "max"
        objective_count = getattr(problem, "objective_count", 1)
        objective_label = (
            f"\tobjectives={objective_count}" if objective_count > 1 else ""
        )
        print(
            f"{problem.name}\t{problem.class_path}\t"
            f"dimension={problem.dimension}\t{direction}{objective_label}"
        )


def print_available_solvers() -> None:
    from src.solvers import available_solvers

    for solver in available_solvers():
        print(f"{solver.name}\t{solver.class_path}\tsource={solver.source}")


if __name__ == "__main__":
    main()
