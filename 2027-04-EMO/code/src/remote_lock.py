from pathlib import Path


REMOTE_EXECUTION_MARKER = ".alice-remote.json"


def require_not_remotely_executing(*paths: Path) -> None:
    """Refuse to modify experiment data carrying an execution-lock marker."""
    checked: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        for candidate in (resolved, resolved.parent):
            if candidate in checked:
                continue
            checked.add(candidate)
            marker = candidate / REMOTE_EXECUTION_MARKER
            if marker.is_file():
                raise RuntimeError(
                    f"Experiment data is locked for remote execution by {marker}. "
                    "Finish the active execution or release its lock before modifying these data."
                )
