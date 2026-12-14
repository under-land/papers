#!/usr/bin/env python3
"""Run a re-setup analysis plan against completed experiment results only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def use_project_venv() -> None:
    venv_dir = Path(__file__).resolve().parent / ".venv"
    venv_python = venv_dir / "bin" / "python"
    if venv_python.exists() and Path(sys.prefix).resolve() != venv_dir.resolve():
        os.execv(venv_python, [str(venv_python), *sys.argv])


def main() -> None:
    use_project_venv()
    from src.analysis_extension import run_existing_analysis

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Existing study directory")
    parser.add_argument("--re-setup", required=True, type=Path, help="Python setup() returning AnalysisExtension")
    parser.add_argument("--max-parallel-analyzers", type=int, default=2)
    parser.add_argument("--experiments", nargs="+", help="Qualified experiment paths to select")
    parser.add_argument("--attempt", default="default", help="Checkpoint attempt identifier")
    parser.add_argument("--revision", help="Alice code revision recorded in the checkpoint")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = run_existing_analysis(
        args.study, args.re_setup,
        max_parallel_analyzers=args.max_parallel_analyzers,
        experiment_names=set(args.experiments) if args.experiments else None,
        attempt=args.attempt,
        revision=args.revision,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
