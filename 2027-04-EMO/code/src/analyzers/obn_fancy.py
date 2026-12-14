"""Offline interactive views of the four canonical multi-objective OBN flavors."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.experiment import Experiment, JsonDict, to_jsonable
from src.problem_descriptions import (
    description_metadata,
    markdown_to_html,
    materialize_description,
)
from src.storage import read_json, write_json

from .base import Analyzer, AnalyzerLevel
from .common import completed_run_dirs
from .obn import (
    OBN_FLAVOR_LABELS,
    POPULATION_OBN_ARTIFACT_DIRECTORY,
    analysis_method_from_spec,
    evaluate_objective_matrix,
    graph_metrics_from_network,
    objective_set_quality,
    population_obn_artifact,
    population_distance_value,
)


DEFAULT_METHOD = "multi_objective_whole_population_genome/earths_mover_continuous"


def classical_mds_distances(distances: np.ndarray) -> tuple[np.ndarray, float]:
    """Return deterministic two-dimensional classical MDS coordinates and fit."""
    count = distances.shape[0]
    if distances.shape != (count, count):
        raise ValueError("MDS requires a square distance matrix.")
    if count == 0:
        return np.empty((0, 2)), 1.0
    squared = distances * distances
    row_means = np.mean(squared, axis=1, keepdims=True)
    gram = -0.5 * (squared - row_means - row_means.T + float(np.mean(squared)))
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    coordinates = np.zeros((count, 2), dtype=float)
    for axis, index in enumerate(order[:2]):
        if eigenvalues[index] <= 0:
            continue
        vector = eigenvectors[:, index]
        if vector[np.argmax(np.abs(vector))] < 0:
            vector = -vector
        coordinates[:, axis] = vector * np.sqrt(eigenvalues[index])
    positive = np.maximum(eigenvalues, 0)
    fit = float(sum(positive[order[:2]]) / sum(positive)) if sum(positive) > 0 else 1.0
    return coordinates, fit


def fancy_network_data(
    problem: Any,
    observations: list[Any],
    *,
    method_name: str = DEFAULT_METHOD,
) -> JsonDict:
    """Build the graph, representative-set embedding, and quality heights."""
    method = analysis_method_from_spec(method_name)
    artifact = population_obn_artifact(observations, method)
    if artifact is None:
        raise ValueError("Fancy OBN requires at least one population observation.")
    return fancy_network_data_from_artifact(problem, artifact)


def fancy_network_data_from_artifact(
    problem: Any,
    artifact: JsonDict,
    fitness_scale: JsonDict | None = None,
    *,
    include_graph_metrics: bool = True,
    precomputed_distances: np.ndarray | None = None,
) -> JsonDict:
    """Add the appropriate layout and quality values to a shared OBN artifact."""
    objective_count = int(getattr(problem, "objective_count", 1))
    if objective_count < 1:
        raise ValueError("An OBN view requires at least one objective.")
    matcher_metadata = artifact.get("matcher") or {}
    if matcher_metadata.get("type") not in (
        "earth_mover_population", "population_distance", "stn_moo_decomposition",
        "stn_single_objective",
    ):
        raise ValueError("Fancy OBN requires a supported set-distance method.")
    population_distance = str(matcher_metadata.get("population_distance", "earth_mover"))
    ground_distance = str(matcher_metadata.get("ground_distance"))
    coordinate_range = float(matcher_metadata.get("coordinate_range", 1.0))
    if ground_distance not in ("normalized_l1", "normalized_hamming"):
        raise ValueError("Fancy OBN supports normalized-L1 and normalized-Hamming populations.")
    binary = ground_distance == "normalized_hamming"
    flavor = str(artifact.get("flavor", "population_genome"))
    state_space = str(artifact.get("state_space", "genome"))
    network = artifact["network"]
    spot_ids = list(artifact["spot_ids"])
    representative_sets = artifact.get("representative_sets") or artifact["centroid_populations"]
    sets = [
        np.asarray(representative_sets[spot_id], dtype=float)
        for spot_id in spot_ids
    ]
    expected_dimension = objective_count if state_space == "objective" else int(problem.dimension)
    for population in sets:
        if (population.ndim != 2 or not len(population)
                or population.shape[1] != expected_dimension
                or not np.all(np.isfinite(population))):
            raise ValueError("Spot representatives must be finite matrices of individuals; migrate flattened artifacts first.")

    count = len(spot_ids)
    stn_layout = matcher_metadata.get("type") in (
        "stn_moo_decomposition", "stn_single_objective"
    )
    direct_objective_layout = state_space == "objective" and objective_count == 2
    if stn_layout:
        points = np.vstack([values[0] for values in sets])
        centered = points - np.mean(points, axis=0, keepdims=True)
        if len(points) > 1:
            _, singular_values, axes = np.linalg.svd(centered, full_matrices=False)
            coordinates = centered @ axes[:2].T
            total = float(np.sum(singular_values * singular_values))
            mds_fit = (
                float(np.sum(singular_values[:2] ** 2) / total) if total > 0 else 1.0
            )
        else:
            coordinates = np.zeros((len(points), 2), dtype=float)
            mds_fit = 1.0
        if coordinates.shape[1] < 2:
            coordinates = np.pad(coordinates, ((0, 0), (0, 2 - coordinates.shape[1])))
        max_coordinate = float(np.max(np.abs(coordinates))) if coordinates.size else 0.0
        if max_coordinate > 0:
            coordinates *= 1.7 / max_coordinate
        raw_coordinates = None
        layout_mode = "decision_space_pca"
    elif direct_objective_layout:
        raw_coordinates = np.vstack([np.mean(values, axis=0) for values in sets])
        lower = np.min(raw_coordinates, axis=0)
        upper = np.max(raw_coordinates, axis=0)
        bounds = getattr(problem, "metadata", {}) or {}
        declared_lower = np.asarray(bounds.get("objective_lower_bounds", []), dtype=float)
        declared_upper = np.asarray(bounds.get("objective_upper_bounds", []), dtype=float)
        if declared_lower.shape == (2,) and declared_upper.shape == (2,):
            lower, upper = declared_lower, declared_upper
        span = np.where(upper > lower, upper - lower, 1.0)
        coordinates = -1.7 + 3.4 * (raw_coordinates - lower) / span
        mds_fit = 1.0
        layout_mode = "objective_space_2d"
    else:
        if precomputed_distances is not None:
            distances = np.asarray(precomputed_distances, dtype=float)
            if (
                distances.shape != (count, count)
                or not np.all(np.isfinite(distances))
                or not np.allclose(distances, distances.T, rtol=0, atol=1e-12)
            ):
                raise ValueError("Saved representative distances are invalid for MDS.")
        else:
            distances = np.zeros((count, count), dtype=float)
            for left in range(count):
                for right in range(left):
                    forward = population_distance_value(
                        sets[left].tolist(), sets[right].tolist(),
                        ground_distance="normalized_l1" if binary else ground_distance,
                        coordinate_range=1.0 if binary else coordinate_range,
                        population_distance=population_distance,
                        sinkhorn_regularization=float(matcher_metadata.get("sinkhorn_regularization", 0.05)),
                        sinkhorn_iterations=int(matcher_metadata.get("sinkhorn_iterations", 200)),
                    )
                    reverse = population_distance_value(
                        sets[right].tolist(), sets[left].tolist(),
                        ground_distance="normalized_l1" if binary else ground_distance,
                        coordinate_range=1.0 if binary else coordinate_range,
                        population_distance=population_distance,
                        sinkhorn_regularization=float(matcher_metadata.get("sinkhorn_regularization", 0.05)),
                        sinkhorn_iterations=int(matcher_metadata.get("sinkhorn_iterations", 200)),
                    )
                    distances[left, right] = distances[right, left] = 0.5 * (forward + reverse)
        coordinates, mds_fit = classical_mds_distances(distances)
        max_coordinate = float(np.max(np.abs(coordinates))) if coordinates.size else 0.0
        if max_coordinate > 0:
            coordinates *= 1.7 / max_coordinate
        raw_coordinates = None
        layout_mode = "set_distance_mds"

    objectives_minimize = list(getattr(
        problem, "objectives_minimize", [bool(getattr(problem, "minimize", True))]
    ))
    metadata = getattr(problem, "metadata", {})
    scale_source = "study_artifact" if fitness_scale is not None else "problem_metadata"
    bounds_metadata = fitness_scale or metadata
    lower = np.asarray(
        bounds_metadata.get("lower_bounds", bounds_metadata.get("objective_lower_bounds", [])),
        dtype=float,
    )
    upper = np.asarray(
        bounds_metadata.get("upper_bounds", bounds_metadata.get("objective_upper_bounds", [])),
        dtype=float,
    )
    fixed_bounds = (
        lower.shape == (objective_count,)
        and upper.shape == (objective_count,)
        and np.all(upper > lower)
    )
    max_hypervolume = float(np.prod(upper - lower)) if fixed_bounds else None
    by_id = {node["id"]: node for node in network["nodes"]}
    nodes = []
    for index, spot_id in enumerate(spot_ids):
        representative = sets[index]
        if state_space == "objective":
            objective_matrix = representative
        else:
            rule = (artifact.get("representative_rules") or {}).get(spot_id)
            population = (
                (representative >= 0.5).astype(int)
                if binary and rule == "elementwise_centroid_of_sorted_sets"
                else representative
            )
            objective_matrix = evaluate_objective_matrix(
                population.tolist(), problem, objective_count
            )
        quality = objective_set_quality(
            objective_matrix,
            objectives_minimize,
            problem,
            objective_bounds=(lower, upper) if fixed_bounds else None,
        )
        if len(objective_matrix) != len(representative) or not np.isfinite(quality):
            raise ValueError(f"Cannot compute finite fitness for every individual of spot {spot_id}.")
        nodes.append({
            **by_id[spot_id],
            "x": float(coordinates[index, 0]),
            "y": float(coordinates[index, 1]),
            "z": 0.0 if direct_objective_layout or not max_hypervolume else float(quality / max_hypervolume),
            "quality": float(quality),
            "hypervolume": float(quality) if fixed_bounds else None,
            "representative_set": representative.tolist(),
            "centroid_population": representative.tolist(),
            "objective_centroid": (
                raw_coordinates[index].tolist() if raw_coordinates is not None else None
            ),
        })
    sidebar = fancy_sidebar_metadata(
        flavor=flavor,
        state_space=state_space,
        layout_mode=layout_mode,
        matcher_metadata=matcher_metadata,
        threshold=float(artifact["threshold"]),
        projection_fit=float(mds_fit),
        fixed_bounds=bool(fixed_bounds),
        objective_count=objective_count,
        scale_source=scale_source if fixed_bounds else "flat_fallback",
        scale_artifact=(fitness_scale or {}).get("artifact"),
    )
    return to_jsonable({
        "schema": "alice.obn_fancy.v2",
        "status": "complete",
        "flavor": flavor,
        "flavor_label": artifact.get("label", flavor),
        "state_space": state_space,
        "layout_mode": layout_mode,
        "objective_count": objective_count,
        "method": artifact["method"],
        "matcher": matcher_metadata,
        "threshold": artifact["threshold"],
        "distance": population_distance,
        "embedding_distance": (
            f"symmetrized_{population_distance}_on_bit_frequency_centroids"
            if binary else f"symmetrized_{population_distance}"
        ),
        "mds_explained_positive_eigenvalue_fraction": mds_fit,
        "max_hypervolume": max_hypervolume,
        "reference_point": None,
        "fitness_scale": {
            "source": scale_source if fixed_bounds else "flat_fallback",
            "artifact": (fitness_scale or {}).get("artifact"),
            "lower_bounds": lower.tolist() if fixed_bounds else None,
            "upper_bounds": upper.tolist() if fixed_bounds else None,
            "normalization_volume": max_hypervolume,
        },
        "base_plane": {
            "default": "empty_grid",
            "resolution": [100, 100],
            "coordinate_system": "world_space_base_plane",
            "axis_labels": (
                list(getattr(problem, "objective_names", [])[:2])
                if layout_mode == "objective_space_2d" else
                ["PCA dimension 1", "PCA dimension 2"]
                if layout_mode == "decision_space_pca" else
                ["MDS dimension 1", "MDS dimension 2"]
            ),
            "options": [
                {"value": "empty_grid", "label": "Empty grid", "available": True},
                {"value": "aggregated_heat", "label": "Aggregated heat", "available": True},
                {"value": "average_height", "label": "Aggregated fitness", "available": True},
                {"value": "fitness_graph", "label": "Fitness graph", "available": False},
            ],
            "fitness_graph": None,
        },
        "sidebar": sidebar,
        "nodes": nodes,
        "edges": network["edges"],
        "statistics": network["statistics"],
        "metric_values": (
            graph_metrics_from_network(network, minimize=False)
            if include_graph_metrics else {}
        ),
    })


def fancy_sidebar_metadata(
    *,
    flavor: str,
    state_space: str,
    layout_mode: str,
    matcher_metadata: JsonDict,
    threshold: float,
    projection_fit: float,
    fixed_bounds: bool,
    objective_count: int,
    scale_source: str,
    scale_artifact: str | None,
) -> JsonDict:
    """Return all labeled explanatory content rendered in the fancy sidebar."""
    stn = flavor in ("stn_moo", "stn_so")
    if stn:
        representation = (
            "Each generation contributes its current best individual to one "
            "trajectory per optimizer run. Nodes are fixed-precision locations "
            "in normalized decision space."
            if flavor == "stn_so" else
            "Five scalar subproblems select one representative solution per "
            "generation. Nodes are fixed-precision locations in normalized "
            "decision space, and the graph is the union of their trajectories."
        )
        layout = (
            "The saved STN is unchanged; this view projects representative "
            "decision-space locations with deterministic PCA so large networks "
            "remain tractable."
        )
        weight_text = (
            "Opaque inner spheres scale with w_stop (optimizer runs ending here). "
            "Translucent outer spheres scale with w_leave (distinct departures)."
            if flavor == "stn_so" else
            "Opaque inner spheres scale with w_stop (weight-vector trajectories "
            "ending here). Translucent outer spheres scale with w_leave "
            "(distinct vector/target departures)."
        )
        aggregation = {
            "heading": "Location merging",
            "method_label": "STN construction",
            "method_value": (
                "Best current individual · run-trajectory union"
                if flavor == "stn_so" else
                "Five-vector Weighted Tchebycheff · graph union"
            ),
            "parameter_label": "Merging epsilon",
            "parameter_value": float(matcher_metadata.get("location_precision", 0.001)),
            "description": (
                "Representative solutions merge exactly when all normalized "
                "decision coordinates map to the same epsilon-precision location. "
                "No distance-threshold clustering is applied."
            ),
        }
        projection = {
            "label": "PCA variance retained",
            "value": projection_fit,
            "description": "Fraction of decision-space variance retained by the two-dimensional display projection.",
        }
        spot_label = "locations"
    else:
        representation = (
            "Each generation is represented by a set of objective vectors."
            if state_space == "objective" else
            "Each generation is represented by a set of solution genomes."
        )
        layout = (
            "Two-objective spot anchors are plotted directly at the centroid of "
            "their representative objective set; no MDS projection is used."
            if layout_mode == "objective_space_2d" else
            "Pairwise distances between representative sets are projected by "
            "two-dimensional classical MDS, which can distort some distances."
        )
        weight_text = (
            "Opaque inner spheres scale with w_stop (runs ending here). "
            "Translucent outer spheres scale with w_leave (runs that leave here)."
        )
        distance = str(matcher_metadata.get("population_distance", "earth_mover"))
        ground = str(matcher_metadata.get("ground_distance", "unknown"))
        aggregation = {
            "heading": "Aggregation",
            "method_label": "Set distance",
            "method_value": f"{distance.replace('_', ' ').title()} · {ground.replace('_', ' ')}",
            "parameter_label": "Spot threshold",
            "parameter_value": threshold,
            "description": (
                "Sets at or below this stored distance threshold merge into the "
                "same online spot."
            ),
        }
        projection = {
            "label": "MDS geometry retained",
            "value": projection_fit,
            "description": "Fraction of positive distance geometry retained by the two-dimensional display projection.",
        }
        spot_label = "spots"
    if layout_mode == "objective_space_2d":
        height = (
            "The objective-space flavor is shown flat so both axes retain their "
            "direct objective interpretation."
        )
    elif fixed_bounds and objective_count == 1:
        height = (
            "Height is normalized single-objective improvement from the saved "
            "worse reference bound (upper for minimization, lower for maximization); "
            "larger values mean better fitness."
        )
    elif fixed_bounds:
        height = (
            "Height is normalized dominated hypervolume, computed from the "
            "problem's fixed objective bounds."
        )
    else:
        height = (
            "The graph is shown flat because this problem does not provide the "
            "fixed objective bounds required for normalized hypervolume."
        )
    return {
        "heading": "How to read this view",
        "interaction_help": (
            "Drag to rotate; hold Shift while dragging (or use the middle mouse "
            "button) to pan. Scroll to zoom."
        ),
        "statistics": {
            "nodes_label": spot_label,
            "edges_label": "directed edges",
            "runs_label": "runs",
            "parameter_label": aggregation["parameter_label"].lower(),
        },
        "representation": {"label": "Representation", "description": representation},
        "layout": {"label": "Layout", "description": layout},
        "height": {"label": "Height", "description": height},
        "network": {
            "heading": "Locations and transitions" if stn else "Spots and transitions",
            "weight_description": weight_text,
            "merged_description": (
                "Color encodes w_merged: adjacent trajectory steps hidden inside "
                "the same location. Directed-edge width and opacity use run count."
                if stn else
                "Color encodes w_merged: adjacent observations hidden inside the "
                "same spot. Directed-edge width and opacity use run count."
            ),
            "color_low_label": "low w_merged",
            "color_high_label": "high",
        },
        "controls": {
            "spot_size_label": "Overall node size" if stn else "Overall spot size",
            "line_size_label": "Line size",
            "show_edges_label": "Show edges",
            "metrics_button_label": "Open graph metrics",
            "reset_button_label": "Reset camera",
            "base_plane_label": "Base plane",
        },
        "aggregation": aggregation,
        "projection": projection,
        "fitness_scaling": {
            "button_label": "Fitness scaling",
            "title": "Where the fitness height comes from",
            "summary": (
                "Study-wide reference box"
                if scale_source == "study_artifact" else
                "Fixed problem bounds"
                if fixed_bounds else
                "Flat fallback"
            ),
            "description": (
                "Height is normalized improvement from the saved worse objective "
                "bound (upper for minimization, lower for maximization), divided "
                "by the one-dimensional reference interval."
                if objective_count == 1 and scale_source == "study_artifact" else
                "Height is hypervolume divided by the volume of a shared reference "
                "box saved by the study analysis."
                if scale_source == "study_artifact" else
                "Height is hypervolume divided by the fixed objective-box volume "
                "declared by the problem."
                if fixed_bounds else
                "No fixed or study-wide reference box is available, so height is zero."
            ),
            "artifact": scale_artifact,
        },
        "objective_count": objective_count,
    }


@dataclass
class OBNFancyAnalyzer(Analyzer):
    name: str = "obn_fancy"
    level: AnalyzerLevel = "experiment"
    method_name: str = DEFAULT_METHOD
    html_filename: str = "obn_fancy.html"
    data_filename: str = "obn_fancy.json"
    artifact_directory: str = POPULATION_OBN_ARTIFACT_DIRECTORY
    view_directory: str = "obn_fancy"
    fitness_scale: JsonDict | None = None

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        analysis_dir = experiment_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        artifact_dir = analysis_dir / self.artifact_directory
        artifact_paths = sorted(artifact_dir.glob("*.json"))
        if not artifact_paths:
            write_json(analysis_dir / self.data_filename, {
                "status": "skipped", "reason": "No saved OBN graph artifacts were found."
            })
            return
        template = Path(__file__).with_name("obn_fancy_template.html").read_text(encoding="utf-8")
        view_dir = analysis_dir / self.view_directory
        view_dir.mkdir(exist_ok=True)
        description = description_metadata(experiment.problem)
        problem_note = ""
        problem_dialog = ""
        if description is not None:
            description_path = materialize_description(description, analysis_dir)
            problem_note = (
                '<button type="button" class="problem-note" id="problem-description-button">'
                f'{escape(description["short"])}</button>'
            )
            problem_dialog = (
                '<dialog id="problem-description-dialog" class="problem-dialog">'
                '<div class="dialog-head"><h2>Problem and decision domain</h2>'
                '<button type="button" id="close-problem-description">Close</button></div>'
                f'<div class="problem-description">{markdown_to_html(description["markdown"])}</div>'
                f'<p><a href="../problem_descriptions/{escape(description_path.name)}" '
                'target="_blank">Open the Markdown artifact</a></p></dialog>'
            )
        loaded_artifacts = {
            artifact_path: read_json(artifact_path) for artifact_path in artifact_paths
        }
        artifacts_by_variant = {
            (
                str(artifact.get("flavor", "population_genome")),
                str(artifact.get("distance_id", artifact_path.stem)),
            ): artifact
            for artifact_path, artifact in loaded_artifacts.items()
        }
        entries = []
        for artifact_path in artifact_paths:
            artifact = loaded_artifacts[artifact_path]
            payload = fancy_network_data_from_artifact(
                experiment.problem, artifact, fitness_scale=self.fitness_scale
            )
            counterpart_flavor = {
                "population_genome": "population_objective",
                "archive_genome": "archive_objective",
            }.get(str(artifact.get("flavor")))
            counterpart = artifacts_by_variant.get((
                counterpart_flavor,
                str(artifact.get("distance_id", artifact_path.stem)),
            )) if counterpart_flavor else None
            fitness_graph = base_plane_fitness_graph(artifact, counterpart, payload["nodes"])
            if fitness_graph is not None:
                payload["base_plane"]["fitness_graph"] = fitness_graph
                payload["base_plane"]["options"][-1]["available"] = True
            payload["experiment"] = experiment_dir.name
            payload["obn_artifact"] = f"{self.artifact_directory}/{artifact_path.name}"
            target_json = view_dir / artifact_path.name
            target_html = view_dir / f"{artifact_path.stem}.html"
            write_json(target_json, payload)
            display_payload = {key: value for key, value in payload.items() if key != "nodes"}
            display_payload["nodes"] = [
                {key: value for key, value in node.items() if key not in ("centroid_population", "representative_set", "representative_state")}
                for node in payload["nodes"]
            ]
            data = json.dumps(display_payload, separators=(",", ":")).replace("</", "<\\/")
            target_html.write_text(
                template.replace("__FANCY_TITLE__", escape(f"{experiment_dir.name}: {artifact.get('label', artifact_path.stem)}"))
                .replace("__PROBLEM_NOTE__", problem_note)
                .replace("__PROBLEM_DIALOG__", problem_dialog)
                .replace("__FANCY_DATA__", data), encoding="utf-8"
            )
            entries.append({
                "label": str(artifact.get("label", artifact_path.stem)),
                "flavor": str(artifact.get("flavor", "population_genome")),
                "flavor_label": OBN_FLAVOR_LABELS.get(
                    str(artifact.get("flavor", "population_genome")),
                    str(artifact.get("flavor", "population_genome")),
                ),
                "distance": str(artifact.get("distance_id", artifact_path.stem)),
                "html": f"{self.view_directory}/{target_html.name}",
            })
        write_json(analysis_dir / self.data_filename, {
            "schema": "alice.obn_fancy_index.v1", "status": "complete",
            "artifacts": entries,
        })
        (analysis_dir / self.html_filename).write_text(
            render_artifact_selector(experiment_dir.name, entries), encoding="utf-8"
        )

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data.update({
            "method_name": self.method_name,
            "html_filename": self.html_filename,
            "data_filename": self.data_filename,
            "artifact_directory": self.artifact_directory,
            "view_directory": self.view_directory,
            "fitness_scale": self.fitness_scale,
        })
        return data


def base_plane_fitness_graph(
    main_artifact: JsonDict,
    objective_artifact: JsonDict | None,
    main_nodes: list[JsonDict],
) -> JsonDict | None:
    """Place objective-space spots in the main graph's saved MDS coordinates."""
    if objective_artifact is None:
        return None
    main_membership = main_artifact.get("observation_spots") or {}
    objective_membership = objective_artifact.get("observation_spots") or {}
    if not main_membership or not objective_membership:
        return None
    coordinates = {node["id"]: (float(node["x"]), float(node["y"])) for node in main_nodes}
    positions: dict[str, list[tuple[float, float]]] = {}
    main_spot_counts: dict[str, dict[str, int]] = {}
    for observation_id, objective_spot in objective_membership.items():
        main_spot = main_membership.get(observation_id)
        if main_spot in coordinates:
            positions.setdefault(str(objective_spot), []).append(coordinates[main_spot])
            counts = main_spot_counts.setdefault(str(objective_spot), {})
            counts[str(main_spot)] = counts.get(str(main_spot), 0) + 1
    by_id = {node["id"]: node for node in objective_artifact["network"]["nodes"]}
    nodes = []
    for spot_id, values in positions.items():
        if spot_id not in by_id:
            continue
        points = np.asarray(values, dtype=float)
        nodes.append({
            **by_id[spot_id],
            "x": float(np.mean(points[:, 0])),
            "y": float(np.mean(points[:, 1])),
            "shared_observations": len(values),
            "main_spots": [
                {"id": main_spot, "observations": count}
                for main_spot, count in sorted(
                    main_spot_counts.get(spot_id, {}).items(),
                    key=lambda item: (-item[1], item[0]),
                )
            ],
        })
    node_ids = {node["id"] for node in nodes}
    edges = [
        edge for edge in objective_artifact["network"]["edges"]
        if edge["source"] in node_ids and edge["target"] in node_ids
    ]
    return to_jsonable({
        "alignment": "mean_main_mds_position_of_shared_run_generation_observations",
        "flavor": objective_artifact.get("flavor"),
        "nodes": nodes,
        "edges": edges,
    })


def render_artifact_selector(title: str, entries: list[Any]) -> str:
    normalized = [
        entry if isinstance(entry, dict) else {
            "label": entry[0], "flavor": "population_genome",
            "flavor_label": "Population · genome", "distance": entry[0], "html": entry[1],
        }
        for entry in entries
    ]
    data = json.dumps(normalized, separators=(",", ":")).replace("</", "<\\/")
    default = next(
        (
            entry for entry in normalized
            if entry["flavor"] == "population_genome"
            and entry["distance"] == "sinkhorn"
        ),
        normalized[0],
    )
    first = escape(str(default["html"]))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}: fancy OBN</title>
<style>html,body{{margin:0;height:100%;font-family:system-ui}}header{{height:58px;padding:10px 18px;background:#172033;color:white;display:flex;gap:14px;align-items:center}}label{{font-size:12px;color:#c8d4e5}}select{{padding:7px;margin-left:5px}}iframe{{border:0;width:100%;height:calc(100% - 58px)}}</style></head>
<body><header><strong>OBN</strong><label>Flavor<select id="flavor"></select></label><label>Distance<select id="distance"></select></label></header>
<iframe id="view" src="{first}" title="Fancy OBN"></iframe><script>
const entries={data},flavor=document.getElementById('flavor'),distance=document.getElementById('distance'),view=document.getElementById('view');
[...new Map(entries.map(item=>[item.flavor,item.flavor_label])).entries()].forEach(([value,label])=>{{const option=document.createElement('option');option.value=value;option.textContent=label;flavor.append(option);}});
function refreshDistances(preferred){{const choices=entries.filter(item=>item.flavor===flavor.value);distance.replaceChildren(...choices.map(item=>{{const option=document.createElement('option');option.value=item.distance;option.textContent=item.distance.replaceAll('_',' ');return option;}}));if(preferred&&choices.some(item=>item.distance===preferred))distance.value=preferred;else if(choices.some(item=>item.distance==='sinkhorn'))distance.value='sinkhorn';refreshView();}}
function refreshView(){{const selected=entries.find(item=>item.flavor===flavor.value&&item.distance===distance.value);if(selected)view.src=selected.html;}}
flavor.addEventListener('change',()=>refreshDistances(distance.value));distance.addEventListener('change',refreshView);flavor.value='population_genome';refreshDistances('sinkhorn');
</script></body></html>"""
