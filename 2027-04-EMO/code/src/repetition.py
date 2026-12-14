from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .experiment import RunContext
from .plotting import load_pickle, save_run_progress_plot
from .runner import load_experiment
from .storage import (
    read_json,
    save_run_failure,
    save_run_result,
    save_run_start,
    write_json,
)


def main(run_dir: Path) -> None:
    args = parse_args()
    summary = repeat_run(run_dir, repetitions=args.count, save_plots=not args.no_plots)
    print(
        f"Wrote {len(summary['repetitions'])} repetitions to "
        f"{summary['repetitions_dir']}"
    )
    if summary["all_match"]:
        print("All repetitions matched result.json and trace.jsonl.")
    else:
        print("At least one repetition differed; inspect reproducibility.json files.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repeat this run with its archived setup.py and stored seed."
    )
    parser.add_argument(
        "--count",
        type=int,
        default=3,
        help="Number of repetitions to run. Defaults to 3.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating overview.png for repetitions.",
    )
    return parser.parse_args()


def repeat_run(
    run_dir: Path,
    repetitions: int = 3,
    save_plots: bool = True,
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    if repetitions <= 0:
        raise ValueError("repetitions must be positive.")

    status = read_json(run_dir / "status.json")
    if status.get("status") != "complete":
        raise ValueError(f"Can only repeat a complete run: {run_dir}")

    setup_path = run_dir / "setup_snapshot.py"
    if not setup_path.exists():
        raise FileNotFoundError(
            f"{setup_path} is missing. Only runs with archived setup files "
            "can be repeated exactly."
        )

    experiment = load_pickle(run_dir / "experiment.pkl")
    if experiment is None:
        experiment = load_experiment(setup_path)
    source_hashes = hash_outputs(run_dir)
    repetitions_dir = run_dir / "repetitions"
    repetitions_dir.mkdir(exist_ok=True)

    reports = []
    for repetition_index in range(repetitions):
        repetition_dir = next_repetition_dir(repetitions_dir)
        context = RunContext(
            run_id=f"{status['run_id']}-repeat-{repetition_index}",
            run_index=int(status["run_index"]),
            seed=int(status["seed"]),
            run_dir=repetition_dir,
            rng=np.random.default_rng(int(status["seed"])),
            shared_inputs=(read_json(run_dir / "line_shared_inputs.json")
                           if (run_dir / "line_shared_inputs.json").exists() else {}),
        )

        save_run_start(experiment, context, setup_path=setup_path)
        try:
            result = experiment.run(context)
        except BaseException as error:
            save_run_failure(context, error)
            raise
        save_run_result(context, result)
        if save_plots:
            save_run_progress_plot(repetition_dir)

        report = build_reproducibility_report(
            run_dir=run_dir,
            repetition_dir=repetition_dir,
            source_hashes=source_hashes,
        )
        write_json(repetition_dir / "reproducibility.json", report)
        reports.append(report)

    summary = {
        "source_run_dir": str(run_dir),
        "repetitions_dir": str(repetitions_dir),
        "source_seed": int(status["seed"]),
        "source_run_index": int(status["run_index"]),
        "all_match": all(report["matches"] for report in reports),
        "repetitions": reports,
    }
    write_json(repetitions_dir / "summary.json", summary)
    return summary


def next_repetition_dir(repetitions_dir: Path) -> Path:
    while True:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = repetitions_dir / f"repetition-{timestamp}"
        if not path.exists():
            return path


def build_reproducibility_report(
    run_dir: Path,
    repetition_dir: Path,
    source_hashes: dict[str, str],
) -> dict[str, Any]:
    repetition_hashes = hash_outputs(repetition_dir)
    comparisons = {
        name: repetition_hashes.get(name) == source_hash
        for name, source_hash in source_hashes.items()
    }
    return {
        "source_run_dir": str(run_dir),
        "repetition_dir": str(repetition_dir),
        "source_hashes": source_hashes,
        "repetition_hashes": repetition_hashes,
        "comparisons": comparisons,
        "matches": all(comparisons.values()),
    }


def hash_outputs(run_dir: Path) -> dict[str, str]:
    outputs = {}
    for name in ("result.json", "trace.jsonl"):
        path = run_dir / name
        if path.exists():
            outputs[name] = file_sha256(path)
    return outputs


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
