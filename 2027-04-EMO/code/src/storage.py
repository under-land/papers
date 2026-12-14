from __future__ import annotations

import hashlib
import json
import pickle
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .experiment import Experiment, OptimizationStep, RunContext, RunResult, to_jsonable

try:
    import dill
except ImportError:
    dill = None


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(to_jsonable(data), indent=2, sort_keys=True) + "\n")


def read_json(path: Path) -> Any:
    data = json.loads(path.read_text())
    if isinstance(data, dict) and data.get("schema") == "alice.experiment_reference.v1":
        return json.loads(resolve_experiment_artifact(path, data).read_text())
    return data


def resolve_experiment_artifact(path: Path, reference: dict | None = None) -> Path:
    """Resolve a run's immutable shared snapshot, validating its checksum."""
    if reference is None:
        if path.exists():
            return path
        reference = json.loads(path.with_suffix(".json").read_text())
    if reference.get("schema") != "alice.experiment_reference.v1":
        return path
    digest = reference["snapshot"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid experiment snapshot digest.")
    # Runs can be quarantined or archived deeper inside their experiment.
    # Immutable shared snapshots stay at the experiment root.
    for parent in path.parent.parents:
        target = parent / ".alice-artifacts" / digest / path.name
        if target.is_file():
            if file_sha256(target) != reference["sha256"][path.name]:
                raise ValueError("Experiment snapshot checksum mismatch.")
            return target
    raise FileNotFoundError(f"Missing experiment snapshot {digest}/{path.name}")


def save_shared_experiment(experiment: Experiment, run_dir: Path) -> None:
    """Publish one regular-file snapshot per distinct experiment, shared by runs.

    Relative, checksummed references survive relocation and ordinary tar archives;
    no symlinks or hard links are required. Atomic publication supports workers.
    """
    config = (json.dumps(to_jsonable(experiment.to_json()), sort_keys=True,
                         separators=(",", ":")) + "\n").encode()
    serializer = dill if dill is not None else pickle
    binary = serializer.dumps(experiment)
    hashes = {"experiment.json": hashlib.sha256(config).hexdigest(),
              "experiment.pkl": hashlib.sha256(binary).hexdigest()}
    digest = hashlib.sha256((hashes["experiment.json"] + hashes["experiment.pkl"]).encode()).hexdigest()
    root = run_dir.parent / ".alice-artifacts"
    root.mkdir(exist_ok=True)
    destination = root / digest
    if not destination.exists():
        temporary = Path(tempfile.mkdtemp(prefix=".publishing-", dir=root))
        try:
            (temporary / "experiment.json").write_bytes(config)
            (temporary / "experiment.pkl").write_bytes(binary)
            try:
                os.rename(temporary, destination)
            except OSError:
                if not destination.is_dir():
                    raise
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    write_json(run_dir / "experiment.json", {
        "schema": "alice.experiment_reference.v1", "snapshot": digest, "sha256": hashes,
    })


def load_run_result(run_dir: Path) -> RunResult:
    """Load legacy embedded results or the compact single-copy trace format."""
    data = read_json(run_dir / "result.json")
    if data.get("schema") == "alice.run_result.v2":
        if data.get("steps_file") != "trace.jsonl":
            raise ValueError("Unsupported result trace reference.")
        with (run_dir / "trace.jsonl").open() as stream:
            steps = [json.loads(line) for line in stream if line.strip()]
    else:
        steps = data.get("steps", [])
    return RunResult([OptimizationStep(**step) for step in steps], data.get("metadata", {}))


def write_pickle(path: Path, data: Any) -> None:
    with path.open("wb") as handle:
        if dill is not None:
            dill.dump(data, handle)
        else:
            pickle.dump(data, handle)


def status_path(run_dir: Path) -> Path:
    return run_dir / "status.json"


def load_status(run_dir: Path) -> dict[str, Any] | None:
    path = status_path(run_dir)
    if not path.exists():
        return None
    return read_json(path)


def write_status(run_dir: Path, status: str, **metadata: Any) -> None:
    write_json(status_path(run_dir), {"status": status, **metadata})


def mark_incomplete_runs_failed(experiment_dir: Path) -> None:
    for run_dir in sorted(experiment_dir.glob("run-*")):
        if not run_dir.is_dir():
            continue
        status = load_status(run_dir)
        if status is None or status.get("status") == "running":
            write_status(
                run_dir,
                "failed",
                reason="Run was incomplete when the experiment was restarted.",
            )


def count_complete_runs(experiment_dir: Path) -> int:
    completed = 0
    for run_dir in sorted(experiment_dir.glob("run-*")):
        status = load_status(run_dir)
        if status and status.get("status") == "complete":
            completed += 1
    return completed


def count_known_runs(experiment_dir: Path) -> int:
    return sum(1 for path in experiment_dir.glob("run-*") if path.is_dir())


def save_run_start(
    experiment: Experiment,
    context: RunContext,
    setup_path: Path | None = None,
) -> None:
    if experiment.storage_mode not in ("legacy", "compact"):
        raise ValueError("storage_mode must be legacy or compact.")
    context.storage_mode = experiment.storage_mode
    context.run_dir.mkdir(parents=True, exist_ok=False)
    write_status(
        context.run_dir,
        "running",
        run_id=context.run_id,
        run_index=context.run_index,
        seed=context.seed,
    )
    if context.storage_mode == "compact":
        save_shared_experiment(experiment, context.run_dir)
    else:
        write_json(context.run_dir / "experiment.json", experiment.to_json())
        write_pickle(context.run_dir / "experiment.pkl", experiment)
    if context.shared_inputs:
        write_json(context.run_dir / "line_shared_inputs.json", context.shared_inputs)
    if setup_path is not None:
        save_setup_snapshot(context.run_dir, setup_path)
        save_repeat_script(context.run_dir)


def save_setup_snapshot(run_dir: Path, setup_path: Path) -> None:
    source = setup_path.resolve()
    snapshot = run_dir / "setup_snapshot.py"
    snapshot.write_bytes(source.read_bytes())
    write_json(
        run_dir / "setup_source.json",
        {
            "source_path": str(source),
            "snapshot_path": snapshot.name,
            "sha256": file_sha256(snapshot),
        },
    )


def save_repeat_script(run_dir: Path) -> None:
    script = run_dir / "repeat.py"
    project_root = Path(__file__).resolve().parents[1]
    script.write_text(
        f"""#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import os
import sys


def find_project_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "go.py").exists() and (candidate / "src").is_dir():
            return candidate
    return Path({str(project_root)!r})


run_dir = Path(__file__).resolve().parent
project_root = find_project_root(run_dir)

venv_dir = project_root / ".venv"
venv_python = venv_dir / "bin" / "python"
if venv_python.exists() and Path(sys.prefix).resolve() != venv_dir.resolve():
    os.execv(venv_python, [str(venv_python), *sys.argv])

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.repetition import main


if __name__ == "__main__":
    main(run_dir)
""",
    )
    script.chmod(0o755)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_run_result(context: RunContext, result: RunResult) -> None:
    if context.storage_mode == "compact":
        # Fitness history and the final optimum remain here; genomes live once.
        payload = {"schema": "alice.run_result.v2", "steps_file": "trace.jsonl",
                   "metadata": to_jsonable(result.metadata)}
        (context.run_dir / "result.json").write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    else:
        write_json(context.run_dir / "result.json", result.to_json())
    with (context.run_dir / "trace.jsonl").open("w") as handle:
        for step in result.steps:
            handle.write(json.dumps(step.to_json(), sort_keys=True) + "\n")
    if context.storage_mode != "compact":
        write_pickle(context.run_dir / "run_result.pkl", result)
    write_status(
        context.run_dir,
        "complete",
        run_id=context.run_id,
        run_index=context.run_index,
        seed=context.seed,
        steps=len(result.steps),
    )


def save_run_failure(context: RunContext, error: BaseException) -> None:
    write_status(
        context.run_dir,
        "failed",
        run_id=context.run_id,
        run_index=context.run_index,
        seed=context.seed,
        error_type=type(error).__name__,
        error=str(error),
    )
