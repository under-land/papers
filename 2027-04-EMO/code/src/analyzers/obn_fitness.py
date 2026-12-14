"""Fitness histories from original bi-objective runs, independent of OBN merging."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np


MODES = ("population", "observed_archive", "evaluated_archive")


def _front(points: np.ndarray) -> np.ndarray:
    """Unique nondominated 2D minimisation points, sorted by first objective."""
    if not len(points):
        return np.empty((0, 2))
    ordered = points[np.lexsort((points[:, 1], points[:, 0]))]
    previous = np.minimum.accumulate(np.r_[np.inf, ordered[:-1, 1]])
    return ordered[ordered[:, 1] < previous]


def normalized_hypervolume(points, lower, upper, minimize) -> float:
    """Use the OBN reference box, without clipping points or values to [0, 1]."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    signs = np.where(minimize, 1., -1.)
    reference = np.where(minimize, upper, lower) * signs
    comparable = points * signs
    useful = comparable[np.all(comparable < reference, axis=1)]
    front = _front(useful)
    if not len(front):
        return 0.
    heights = np.r_[reference[1], front[:-1, 1]] - front[:, 1]
    return float(np.sum((reference[0] - front[:, 0]) * heights) / np.prod(upper - lower))


def _matrix(values):
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != 2 or not len(matrix) or not np.all(np.isfinite(matrix)):
        raise ValueError("Fitness histories require finite nonempty bi-objective values.")
    return matrix


def run_fitness_history(run_dir: Path, lower, upper, minimize) -> dict:
    run_dir = Path(run_dir)
    raw = (run_dir / "result.json").read_bytes()
    result = json.loads(raw)
    metadata = result.get("metadata", {})
    history = metadata.get("fitness_history", {})
    samples = metadata.get("samples", [])
    directions = history.get("objectives_minimize")
    if directions is not None and directions != list(minimize):
        raise ValueError("Recorded fitness history has different objective directions.")
    lookup = {}
    for sample in samples:
        key = tuple(sample["solution"])
        value = tuple(sample["objectives"])
        if key in lookup and lookup[key] != value:
            raise ValueError("One recorded solution has conflicting objective values.")
        lookup[key] = value
    all_values = _matrix([s["objectives"] for s in samples]) if samples else None
    trace_hash = None
    if history.get("steps"):
        frames = [(int(i), int(e), _matrix(values)) for i, e, values in history["steps"] if values]
    else:
        steps = result.get("steps")
        if steps is None:
            trace = (run_dir / "trace.jsonl").read_bytes()
            trace_hash = hashlib.sha256(trace).hexdigest()
            steps = [json.loads(line) for line in trace.splitlines() if line.strip()]
        frames = []
        for step in steps:
            if not step.get("current_solutions"):
                continue
            try:
                values = [lookup[tuple(s)] for s in step["current_solutions"]]
            except KeyError as error:
                raise ValueError("A recorded population has no saved objective values; no benchmark was re-evaluated.") from error
            frames.append((int(step["iteration"]), int(step["evaluation_count"]), _matrix(values)))
    if not frames:
        raise ValueError("No recorded populations are available for this run.")
    output = {"run": run_dir.name, "iterations": [], "evaluations": [], **{k: [] for k in MODES},
              "source_sha256": hashlib.sha256(raw).hexdigest(), "trace_sha256": trace_hash,
              "population_source": "fitness_history" if history.get("steps") else "recorded_population_sample_lookup"}
    status = json.loads((run_dir / "status.json").read_text())
    output.update(seed=status.get("seed"), run_index=status.get("run_index"))
    observed = np.empty((0, 2))
    evaluated = np.empty((0, 2))
    signs = np.where(minimize, 1., -1.)
    previous_evaluations = 0
    previous_iteration = -1
    for iteration, evaluations, values in frames:
        if iteration <= previous_iteration or evaluations < previous_evaluations:
            raise ValueError("Run checkpoints must be ordered by iteration and evaluations.")
        output["iterations"].append(iteration)
        output["evaluations"].append(evaluations)
        output["population"].append(normalized_hypervolume(values, lower, upper, minimize))
        observed = _front(np.vstack([observed, values * signs]))
        output["observed_archive"].append(normalized_hypervolume(observed * signs, lower, upper, minimize))
        if all_values is not None:
            if evaluations > len(all_values):
                raise ValueError("Saved samples do not cover a recorded evaluation checkpoint.")
            evaluated = _front(np.vstack([evaluated, all_values[previous_evaluations:evaluations] * signs]))
            output["evaluated_archive"].append(normalized_hypervolume(evaluated * signs, lower, upper, minimize))
        else:
            output["evaluated_archive"].append(None)
        previous_evaluations, previous_iteration = evaluations, iteration
    return output


def average_histories(runs: list[dict]) -> dict:
    """Equal weight per run at exactly matching checkpoints; never interpolate."""
    result = {}
    for mode in MODES:
        groups = defaultdict(list)
        for run in runs:
            for iteration, evaluations, value in zip(run["iterations"], run["evaluations"], run[mode]):
                if value is not None:
                    groups[evaluations, iteration].append(value)
        result[mode] = [
            {"evaluations": e, "iteration": i, "mean": float(np.mean(values)),
             "std": float(np.std(values, ddof=1)) if len(values) > 1 else None, "n": len(values)}
            for (e, i), values in sorted(groups.items())
        ]
    return result


def experiment_fitness_data(experiment_dir: Path, fitness_scale=None) -> dict:
    experiment_dir = Path(experiment_dir)
    runs = [p for p in sorted(experiment_dir.glob("run-*"))
            if (p / "status.json").is_file()
            and json.loads((p / "status.json").read_text()).get("status") == "complete"]
    if not runs:
        raise ValueError("No completed runs are available.")
    problem = json.loads((runs[0] / "experiment.json").read_text())["problem"]
    if problem.get("objective_count", 1) != 2:
        raise ValueError("This fitness popup currently supports bi-objective runs.")
    minimize = problem.get("objectives_minimize", [problem.get("minimize", True)] * 2)
    scale = fitness_scale or problem.get("metadata", {})
    lower = scale.get("lower_bounds", scale.get("objective_lower_bounds"))
    upper = scale.get("upper_bounds", scale.get("objective_upper_bounds"))
    if (np.shape(lower) != (2,) or np.shape(upper) != (2,) or len(minimize) != 2
            or not np.all(np.isfinite([lower, upper])) or np.any(np.asarray(upper) <= lower)):
        raise ValueError("A finite fixed bi-objective reference box is required.")
    volume = float(np.prod(np.asarray(upper) - lower))
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("The reference box must have finite positive volume.")
    histories = [run_fitness_history(p, lower, upper, minimize) for p in runs]
    return {"schema": "alice.obn_fitness_experiment.v1", "status": "complete",
            "reference_box": {"lower_bounds": list(lower), "upper_bounds": list(upper),
                              "objectives_minimize": list(minimize), "normalization_volume": volume,
                              "source": scale.get("source", "problem_metadata")},
            "algorithm": {"id": experiment_dir.name, "label": experiment_dir.name,
                          "runs": histories, "averages": average_histories(histories)}}


def fitness_bundle(histories: list[dict], setting: str, labels=None) -> dict:
    complete = [item for item in histories if item.get("status") == "complete"]
    if not complete:
        return {"schema": "alice.obn_fitness.v1", "status": "unavailable", "setting": setting,
                "reason": "; ".join(item.get("reason", "No histories") for item in histories)}
    reference = complete[0]["reference_box"]
    for item in complete:
        if any(item["reference_box"][k] != reference[k] for k in
               ("lower_bounds", "upper_bounds", "objectives_minimize")):
            raise ValueError("Algorithms cannot be compared with different reference boxes.")
    algorithms = [{**item["algorithm"], "label": (labels or {}).get(item["algorithm"]["id"], item["algorithm"]["label"])}
                  for item in complete]
    if len({a["id"] for a in algorithms}) != len(algorithms):
        raise ValueError("Duplicate algorithms in one fitness setting.")
    return {"schema": "alice.obn_fitness.v1", "status": "complete", "setting": setting,
            "reference_box": reference, "algorithms": algorithms,
            "unavailable_algorithms": [item.get("reason") for item in histories if item.get("status") != "complete"]}


def render_fitness_html(bundle: dict) -> str:
    template = Path(__file__).with_name("obn_fitness_template.html").read_text(encoding="utf-8")
    return template.replace("__FITNESS_DATA__", json.dumps(bundle, separators=(",", ":"), allow_nan=False).replace("</", "<\\/"))


def write_experiment_fitness(experiment_dir: Path, fitness_scale=None) -> dict:
    try:
        data = experiment_fitness_data(experiment_dir, fitness_scale)
    except (ValueError, FileNotFoundError) as error:
        data = {"schema": "alice.obn_fitness_experiment.v1", "status": "unavailable", "reason": str(error)}
    analysis = Path(experiment_dir) / "analysis"
    analysis.mkdir(exist_ok=True)
    (analysis / "obn_fitness.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    (analysis / "obn_fitness.html").write_text(render_fitness_html(fitness_bundle([data], Path(experiment_dir).parent.name)))
    return data


def add_fitness_popup(html: str, history_file: str) -> str:
    """Add only presentation markup, preserving the embedded OBN graph verbatim."""
    start, end = "<!-- OBN_FITNESS_POPUP_START -->", "<!-- OBN_FITNESS_POPUP_END -->"
    if start in html:
        a = html.index(start)
        html = html[:a] + html[html.index(end, a) + len(end):]
    button = '<button type="button" id="fitness-history-button">Fitness histories</button>'
    html = html.replace(button, "")
    html, count = re.subn(r'(<button\b[^>]*id="comparison-button"[^>]*>.*?</button>)',
                          lambda match: match[1] + button, html, count=1, flags=re.S)
    if count != 1:
        raise ValueError("Cannot locate the OBN figure button for the fitness popup.")
    url = json.dumps(history_file).replace("</", "<\\/")
    block = f'''{start}
<style>.sidebar-top{{gap:8px;flex-wrap:wrap}}#fitness-history-dialog{{width:min(1300px,96vw);height:min(1050px,94vh);max-width:none;max-height:none;padding:0;overflow:hidden}}#fitness-history-dialog iframe{{border:0;width:100%;height:calc(100% - 54px)}}#fitness-history-dialog .dialog-head{{height:54px;align-items:center;padding:9px 15px;border-bottom:1px solid var(--line)}}#fitness-history-dialog h2{{margin:0;font-size:17px}}</style>
<dialog id="fitness-history-dialog" aria-labelledby="fitness-history-title"><div class="dialog-head"><h2 id="fitness-history-title">Fitness histories</h2><button type="button" id="close-fitness-history">Close</button></div><iframe id="fitness-history-frame" title="Run fitness curves and averages"></iframe></dialog>
<script>(()=>{{const dialog=document.getElementById("fitness-history-dialog"),frame=document.getElementById("fitness-history-frame");document.getElementById("fitness-history-button").addEventListener("click",()=>{{const mode=DATA.flavor.startsWith("archive_")?"observed_archive":"population";frame.src={url}+"#"+encodeURIComponent(JSON.stringify({{mode,algorithm:DATA.experiment}}));dialog.showModal()}});document.getElementById("close-fitness-history").addEventListener("click",()=>dialog.close());dialog.addEventListener("close",()=>{{frame.src="about:blank"}})}})();</script>
{end}'''
    return html.replace("</body>", block + "\n</body>")
