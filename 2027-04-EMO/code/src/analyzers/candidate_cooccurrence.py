"""Single-candidate MDS views with generation and whole-run co-occurrence."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from html import escape
from itertools import combinations
import json
import hashlib
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
from scipy.spatial.distance import cdist

from src.experiment import Experiment, JsonDict, to_jsonable
from src.storage import load_status, read_json, write_json
from .base import Analyzer
from .common import completed_run_dirs
from .study_level import StudyAnalyzer


def embedded(data: Any) -> str:
    return json.dumps(to_jsonable(data), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")


def candidate_mds(candidates: np.ndarray, problem: Any, max_landmarks: int | None = 256,
                  seed: int = 0, *, fast_binary_distances: bool = False) -> tuple[np.ndarray, JsonDict]:
    """Classical MDS, with batched landmark extension for large collections.

    Distances are between individual encodings, never population summaries.
    A fixed landmark set and embedding cover all generations in an experiment.
    """
    if max_landmarks is not None and max_landmarks < 2:
        raise ValueError("max_landmarks must be at least two or None for exact MDS.")
    count, dimension = candidates.shape
    metadata = getattr(problem, "metadata", {})
    binary = getattr(problem, "variable_type", None) == "binary" or metadata.get("variable_type") == "binary"
    if binary:
        if not np.all(np.isin(candidates, [0, 1])):
            raise ValueError("Binary candidate encodings must contain only zero and one.")
        transformed = candidates
        def distance(a, b):
            if fast_binary_distances and dimension <= 2 ** 24:
                # Binary dot products count shared ones exactly in float32.
                # Convert to float64 before normalization, matching cdist's
                # normalized Hamming values without its per-coordinate loop.
                shared = (a.astype(np.float32) @ b.astype(np.float32).T).astype(float)
                return (a.sum(axis=1, dtype=float)[:, None]
                        + b.sum(axis=1, dtype=float)[None, :] - 2 * shared) / dimension
            return cdist(a, b, metric="hamming")
    else:
        lower = np.broadcast_to(np.asarray(problem.lower_bound, dtype=float), (dimension,))
        upper = np.broadcast_to(np.asarray(problem.upper_bound, dtype=float), (dimension,))
        if not np.all(np.isfinite([lower, upper])) or np.any(upper <= lower):
            raise ValueError("Continuous candidate MDS needs finite ordered bounds.")
        transformed = (candidates - lower) / (upper - lower)
        def distance(a, b):
            return cdist(a, b, metric="cityblock") / dimension
    size = count if max_landmarks is None else min(count, max_landmarks)
    indexes = np.arange(count) if size == count else np.sort(
        np.random.default_rng(seed).choice(count, size=size, replace=False)
    )
    landmarks = transformed[indexes]
    squared = distance(landmarks, landmarks) ** 2
    row_mean = squared.mean(axis=0)
    grand_mean = float(squared.mean())
    gram = -0.5 * (squared - row_mean[None, :] - row_mean[:, None] + grand_mean)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    axes = np.zeros((size, 2))
    cutoff = max(0.0, float(eigenvalues.max())) * 1e-12
    for axis, index in enumerate(order[:2]):
        if eigenvalues[index] > cutoff:
            vector = eigenvectors[:, index]
            if vector[np.argmax(np.abs(vector))] < 0:
                vector = -vector
            axes[:, axis] = vector / np.sqrt(eigenvalues[index])
    coordinates = np.zeros((count, 2))
    for start in range(0, count, 2048):
        block = distance(transformed[start:start + 2048], landmarks) ** 2
        cross_gram = -0.5 * (block - block.mean(axis=1, keepdims=True) - row_mean + grand_mean)
        coordinates[start:start + len(block)] = cross_gram @ axes
    positive = np.maximum(eigenvalues, 0)
    return coordinates, {
        "method": "classical_mds" if size == count else "landmark_classical_mds",
        "individual_distance": "normalized_hamming" if binary else "normalized_l1",
        "landmark_count": size, "landmark_seed": seed,
        "landmark_candidate_ids": indexes.tolist(),
        "landmark_positive_geometry_retained": float(positive[order[:2]].sum() / positive.sum()) if positive.sum() else 1.0,
        "scope": "all_recorded_generations_of_this_experiment",
        **({} if binary else {"distance_bounds": [lower.tolist(), upper.tolist()]}),
    }


def global_dominance_counts(objectives: np.ndarray, occurrences: np.ndarray,
                            minimize: list[bool]) -> np.ndarray:
    """Count strictly Pareto-dominating occurrences, retaining exact objective ties.

    The two-objective sweep uses a Fenwick prefix tree, avoiding a quadratic
    comparison matrix for the study's tens of thousands of distinct candidates.
    Other objective counts use bounded-memory blocks of exact comparisons.
    """
    values = np.asarray(objectives, dtype=float)
    weights = np.asarray(occurrences, dtype=np.int64)
    if (values.ndim != 2 or values.shape[1] != len(minimize)
            or weights.shape != (len(values),) or np.any(weights < 0)
            or not np.all(np.isfinite(values))):
        raise ValueError("Dominance counts need finite objective vectors and nonnegative occurrence weights.")
    values = values * np.where(minimize, 1.0, -1.0)
    if values.shape[1] == 2:
        unique, inverse = np.unique(values, axis=0, return_inverse=True)
        totals = np.zeros(len(unique), dtype=np.int64)
        np.add.at(totals, inverse, weights)
        ranks = np.searchsorted(np.unique(unique[:, 1]), unique[:, 1]) + 1
        tree = np.zeros(len(unique) + 1, dtype=np.int64)
        counts = np.zeros(len(unique), dtype=np.int64)
        # np.unique orders vectors lexicographically. Every earlier vector with
        # second coordinate <= this one dominates it; equal vectors are grouped
        # and inserted only after their query, so ties never dominate each other.
        for index, rank in enumerate(ranks):
            cursor = int(rank)
            total = 0
            while cursor:
                total += int(tree[cursor])
                cursor -= cursor & -cursor
            counts[index] = total
            cursor = int(rank)
            while cursor < len(tree):
                tree[cursor] += totals[index]
                cursor += cursor & -cursor
        return counts[inverse]
    counts = np.zeros(len(values), dtype=np.int64)
    for start in range(0, len(values), 128):
        targets = values[start:start + 128, None, :]
        dominates = np.all(values[None, :, :] <= targets, axis=2) & np.any(values[None, :, :] < targets, axis=2)
        counts[start:start + len(targets)] = dominates @ weights
    return counts


def cooccurrence_data(problem: Any, run_dirs: list[Path], *, max_landmarks: int | None = 256,
                      seed: int = 0, fitness_scale: JsonDict | None = None) -> JsonDict:
    objective_count = int(getattr(problem, "objective_count", 1))
    directions = list(getattr(problem, "objectives_minimize", None) or [bool(problem.minimize)] * objective_count)
    if objective_count <= 0 or len(directions) != objective_count:
        raise ValueError("Objective directions must match the positive objective count.")
    dimension = int(problem.dimension)
    if dimension <= 0:
        raise ValueError("Candidate encodings require a positive dimension.")
    candidates = []
    ids = {}
    archive_occurrences = Counter()
    archive_populations = Counter()
    archives = []
    archive_runs = []
    progression_runs = []
    used_fitness_history = False
    step_units = set()
    maximum_kept = 0
    frames = defaultdict(lambda: {"occurrences": Counter(), "populations": Counter(),
                                  "edges": Counter(), "runs": []})
    for run in run_dirs:
        seen_iterations = set()
        run_occurrences = Counter()
        progression_steps = []
        with (run / "trace.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                step = json.loads(line)
                rows = step.get("current_solutions") or []
                if not rows:
                    continue
                iteration = int(step["iteration"])
                if iteration in seen_iterations:
                    raise ValueError(f"More than one population for generation {iteration} in {run.name}.")
                seen_iterations.add(iteration)
                frame = frames[iteration]
                population = []
                for row in rows:
                    array = np.asarray(row)
                    if array.ndim != 1 or array.shape != (dimension,) or not np.all(np.isfinite(array)):
                        raise ValueError("Candidates must be finite one-dimensional encodings of the declared dimension.")
                    encoding = array.tolist()
                    # Numeric identity is exact; no rounding or genotype quantization.
                    key = tuple(encoding)
                    if key not in ids:
                        identifier = len(candidates)
                        values = np.asarray(problem.evaluate(encoding), dtype=float).reshape(-1)
                        if values.size != objective_count or not np.all(np.isfinite(values)):
                            raise ValueError("Each candidate must have the declared number of finite objective values.")
                        fitness = float(values[0]) if objective_count == 1 else values.tolist()
                        ids[key] = identifier
                        candidates.append({"id": identifier, "encoding": encoding,
                                           "encoding_text": json.dumps(encoding, allow_nan=False),
                                           "fitness": fitness, "fitness_text": repr(fitness)})
                    population.append(ids[key])
                progression_steps.append([iteration, step.get("evaluation_count"),
                                          [candidates[identifier]["fitness"] for identifier in population]])
                distinct = sorted(set(population))
                maximum_kept = max(maximum_kept,len(population))
                run_occurrences.update(population)
                frame["occurrences"].update(population)
                frame["populations"].update(distinct)
                # One contribution per containing population, irrespective of
                # repeated copies of either genotype inside that population.
                frame["edges"].update(combinations(distinct, 2))
                frame["runs"].append(run.name)
        if run_occurrences:
            status = load_status(run) or {}
            result_path = run / "result.json"
            metadata = read_json(result_path).get("metadata", {}) if result_path.exists() else {}
            history = metadata.get("fitness_history", {})
            step_units.add(metadata.get("step_unit") or "generation")
            used_fitness_history = used_fitness_history or bool(history.get("steps"))
            progression_runs.append({"id": run.name, "seed": status.get("seed"),
                                     "steps": sorted(history.get("steps") or progression_steps,
                                                     key=lambda step: step[0])})
            archives.append(sorted(run_occurrences))
            archive_runs.append(run.name)
            archive_occurrences.update(run_occurrences)
            archive_populations.update(run_occurrences.keys())
    if len(step_units) > 1:
        raise ValueError("Cannot pool different optimizer step units into one co-occurrence view.")
    if not candidates:
        return {"schema": "alice.candidate_cooccurrence.v1", "status": "skipped",
                "reason": "No recorded populations in completed runs."}
    coordinates, layout = candidate_mds(np.asarray([c["encoding"] for c in candidates], dtype=float),
                                        problem, max_landmarks, seed)
    for candidate, point in zip(candidates, coordinates):
        candidate.update(x=float(point[0]), y=float(point[1]))
    fitness_values = [c["fitness"] for c in candidates]
    lower, upper = (min(fitness_values), max(fitness_values)) if objective_count == 1 else (0, 0)
    scale_source = "all_recorded_candidates"
    if fitness_scale is not None and objective_count == 1:
        bounds = np.asarray([fitness_scale["lower_bounds"], fitness_scale["upper_bounds"]], dtype=float)
        if bounds.shape != (2, 1) or not np.all(np.isfinite(bounds)) or bounds[1, 0] <= bounds[0, 0]:
            raise ValueError("Candidate colours require finite ordered scalar fitness bounds.")
        lower, upper = float(bounds[0, 0]), float(bounds[1, 0])
        scale_source = "shared_study_bounds"
    dominance = None
    if objective_count > 1:
        all_occurrences = Counter()
        for frame in frames.values():
            all_occurrences.update(frame["occurrences"])
        counts = global_dominance_counts(np.asarray(fitness_values),
                                         np.asarray([all_occurrences[i] for i in range(len(candidates))]),
                                         directions)
        for candidate, count in zip(candidates, counts):
            candidate["dominance_count"] = int(count)
        dominance = {"lower": 0, "upper": int(counts.max()),
                     "source": "all_recorded_generations_and_runs_of_this_experiment",
                     "count_unit": "individual_occurrences_including_repeated_encodings",
                     "total_individual_occurrences": sum(all_occurrences.values()),
                     "definition": "all_objectives_no_worse_and_at_least_one_strictly_better",
                     "zero_colour": "bright_red", "maximum_colour": "deep_blue"}
    return to_jsonable({
        "schema": "alice.candidate_cooccurrence.v1", "status": "complete",
        "step_unit":next(iter(step_units),"generation"),
        "candidate_set_semantics":"kept_candidates", "single_candidate_steps":maximum_kept == 1,
        "problem": problem.name, "dimension": dimension, "minimize": bool(problem.minimize),
        "objective_count": objective_count, "objectives_minimize": directions,
        "colour_mode": "global_dominance_count" if dominance is not None else "fitness",
        "dominance_scale": dominance,
        "completed_runs": len(run_dirs), "layout": layout,
        "fitness_scale": {"lower": lower, "upper": upper, "source": scale_source},
        "candidate_identity": "exact_numeric_encoding_with_duplicate_occurrence_counts",
        "fitness_source": "deterministic_problem_evaluated_once_per_unique_encoding",
        "edge_weight": "number_of_populations_containing_both_distinct_candidates_at_generation",
        "node_encoding": "candidate_id, individual_occurrences, containing_populations",
        "edge_encoding": "source_candidate_id, target_candidate_id, containing_populations",
        "nodes": candidates,
        "fitness_progression": {
            "schema": "alice.fitness_progression.v1",
            "population_encoding": "iteration,evaluation_count,individual_fitnesses_including_duplicates",
            "source": ("optimizer_fitness_history_or_recorded_current_populations"
                       if used_fitness_history else "recorded_current_populations"),
            "runs": progression_runs,
        },
        "all_time": {
            "runs": archive_runs,
            "nodes": [[i, count, archive_populations[i]]
                      for i, count in sorted(archive_occurrences.items())],
            "run_candidates": archives,
            "edge_weight": "number_of_run_archives_containing_both_distinct_candidates",
        },
        "generations": [{"iteration": j, "runs": frame["runs"],
                         "nodes": [[i, count, frame["populations"][i]] for i, count in sorted(frame["occurrences"].items())],
                         "edges": [[a, b, weight] for (a, b), weight in sorted(frame["edges"].items())]}
                        for j, frame in sorted(frames.items())],
    })


def write_chunked_view(output: Path, data: JsonDict, data_filename: str,
                       html_filename: str, template: str, title: str) -> None:
    """Write each payload once as file:// compatible classic-script assets.

    Startup needs coordinates and the last frame. Genomes, other frames, fitness
    histories and whole-run archives are loaded only when requested by the UI.
    """
    asset_dir = output / (Path(html_filename).stem + "_assets")
    asset_dir.mkdir(exist_ok=True)
    files = {}

    def asset(key: str, payload: Any) -> str:
        content = f"window.ALICE_COOCCURRENCE_ASSETS=window.ALICE_COOCCURRENCE_ASSETS||{{}};window.ALICE_COOCCURRENCE_ASSETS[{embedded(key)}]={embedded(payload)};\n"
        digest = hashlib.sha256(content.encode()).hexdigest()[:16]
        path = asset_dir / f"{key}-{digest}.js"
        path.write_text(content, encoding="utf-8")
        files[key] = path.relative_to(output).as_posix()
        return key

    chunk_size = 500
    for start in range(0, len(data["nodes"]), chunk_size):
        asset(f"encodings-{start // chunk_size}", [
            [node["id"], node["encoding"]] for node in data["nodes"][start:start + chunk_size]
        ])
    generations = []
    for index, frame in enumerate(data["generations"]):
        if index == len(data["generations"]) - 1:
            generations.append(frame)
        else:
            key = asset(f"generation-{index}", frame)
            generations.append({"iteration": frame["iteration"], "asset": key})
    asset("all-time", data["all_time"])
    asset("fitness", data["fitness_progression"])
    base = {k: v for k, v in data.items() if k not in ("nodes", "generations", "all_time", "fitness_progression")}
    base.update(nodes=[{k: v for k, v in node.items() if k not in ("encoding", "encoding_text")}
                       for node in data["nodes"]], generations=generations,
                asset_files=dict(files), detail_chunk_size=chunk_size,
                all_time_asset="all-time", fitness_asset="fitness")
    bootstrap = "window.ALICE_COOCCURRENCE_DATA=" + embedded(base) + ";\n"
    digest = hashlib.sha256(bootstrap.encode()).hexdigest()[:16]
    base_path = asset_dir / f"base-{digest}.js"
    base_path.write_text(bootstrap, encoding="utf-8")
    assets = [base_path.relative_to(output).as_posix(), *files.values()]
    write_json(output / data_filename, {
        "schema": "alice.candidate_cooccurrence_manifest.v1", "status": data["status"],
        "html": html_filename, "data_format": "chunked", "assets": assets,
        "candidate_count": len(data["nodes"]), "generation_count": len(generations),
        "completed_runs": data["completed_runs"],
    })
    loader = (f'<script data-cooccurrence-manifest="{escape(data_filename, quote=True)}" '
              f'src="{escape(assets[0], quote=True)}"></script>')
    (output / html_filename).write_text(
        template.replace("__TITLE__", escape(title))
        .replace("<!--__DATA_LOADER__-->", loader)
        .replace("__DATA__", "window.ALICE_COOCCURRENCE_DATA"), encoding="utf-8")


@dataclass
class CandidateCooccurrenceAnalyzer(Analyzer):
    name: str = "candidate_cooccurrence"
    level: str = "experiment"
    html_filename: str = "candidate_cooccurrence.html"
    data_filename: str = "candidate_cooccurrence.json"
    max_landmarks: int | None = 256
    layout_seed: int = 0
    fitness_scale: JsonDict | None = None
    data_format: str = "embedded"
    max_all_time_edges: int = 50000

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        if self.data_format not in ("embedded", "chunked"):
            raise ValueError("data_format must be embedded or chunked.")
        if isinstance(self.max_all_time_edges, bool) or not isinstance(self.max_all_time_edges, int) or self.max_all_time_edges < 1:
            raise ValueError("max_all_time_edges must be a positive integer.")
        data = cooccurrence_data(experiment.problem, completed_run_dirs(experiment_dir),
                                 max_landmarks=self.max_landmarks, seed=self.layout_seed,
                                 fitness_scale=self.fitness_scale)
        output = experiment_dir / "analysis"
        output.mkdir(exist_ok=True)
        data["html"] = self.html_filename
        data["max_all_time_edges"] = self.max_all_time_edges
        if data["status"] == "complete":
            template = Path(__file__).with_name("candidate_cooccurrence_template.html").read_text(encoding="utf-8")
            if self.data_format == "chunked":
                write_chunked_view(output, data, self.data_filename, self.html_filename,
                                   template, experiment.name or experiment_dir.name)
                return
            (output / self.html_filename).write_text(
                template.replace("__TITLE__", escape(experiment.name or experiment_dir.name))
                        .replace("__DATA__", embedded(data)), encoding="utf-8")
        write_json(output / self.data_filename, data)

    def to_json(self) -> JsonDict:
        return to_jsonable({**super().to_json(), "html_filename": self.html_filename,
                           "data_filename": self.data_filename, "max_landmarks": self.max_landmarks,
                           "layout_seed": self.layout_seed, "fitness_scale": self.fitness_scale,
                           "data_format": self.data_format, "max_all_time_edges": self.max_all_time_edges})


@dataclass
class GlobalCandidateCooccurrenceStudyAnalyzer(StudyAnalyzer):
    name: str = "candidate_cooccurrence_global"
    output_filename: str = "candidate_cooccurrence_global.html"
    summary_filename: str = "candidate_cooccurrence_global.json"
    experiment_groups: dict[str, dict[str, str]] | None = None
    setting_labels: dict[str, str] | None = None
    algorithm_labels: dict[str, str] | None = None
    shared_embedding: bool = False
    shared_max_landmarks: int | None = 256
    shared_layout_seed: int = 0

    def analyze_study(self, study_dir: Path, experiment_dirs: list[Path]) -> None:
        by_relative = {p.relative_to(study_dir).as_posix(): p for p in experiment_dirs}
        groups = self.experiment_groups or {name: {name: name} for name in by_relative}
        settings = {}
        missing = []
        for setting, algorithms in groups.items():
            available = {}
            for algorithm, relative in algorithms.items():
                directory = by_relative.get(relative)
                index = directory / "analysis/candidate_cooccurrence.json" if directory else None
                if index is None or not index.is_file():
                    missing.append(relative)
                    continue
                data = json.loads(index.read_text(encoding="utf-8"))
                target = directory / "analysis" / data.get("html", "candidate_cooccurrence.html")
                if data.get("status") != "complete" or not target.is_file():
                    missing.append(relative)
                    continue
                available[algorithm] = {"label": (self.algorithm_labels or {}).get(algorithm, algorithm),
                                        "url": "../" + quote(target.relative_to(study_dir).as_posix(), safe="/")}
            if available:
                settings[setting] = {"label": (self.setting_labels or {}).get(setting, setting),
                                     "algorithms": available}
        if self.shared_embedding and settings:
            from .shared_candidate_embedding import add_shared_embeddings
            add_shared_embeddings(study_dir, settings, max_landmarks=self.shared_max_landmarks,
                                  seed=self.shared_layout_seed)
        output = study_dir / "analysis"
        output.mkdir(exist_ok=True)
        write_json(output / self.summary_filename, {
            "status": "complete" if settings and not missing else "partial" if settings else "skipped",
            "settings": settings, "missing_experiments": missing,
        })
        if settings:
            template = Path(__file__).with_name("candidate_cooccurrence_global_template.html").read_text(encoding="utf-8")
            (output / self.output_filename).write_text(template.replace("__DATA__", embedded(settings)), encoding="utf-8")

    def to_json(self) -> JsonDict:
        return {**super().to_json(), "output_filename": self.output_filename,
                "summary_filename": self.summary_filename, "experiment_groups": self.experiment_groups,
                "setting_labels": self.setting_labels, "algorithm_labels": self.algorithm_labels,
                "shared_embedding": self.shared_embedding,
                "shared_max_landmarks": self.shared_max_landmarks,
                "shared_layout_seed": self.shared_layout_seed}
