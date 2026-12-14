"""Resumable, versioned pairwise set distances for opt-in OBN merging.

The matrix is deliberately separate from graph artifacts: several threshold
rules and a nested spot graph can reuse the same expensive distances.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

from src.experiment import JsonDict, to_jsonable
from src.storage import read_json, write_json

from .obn import (
    ConsecutiveSpotTransitionPolicy,
    MatchedSpotObservation,
    SpotDefinition,
    SpotObservation,
    aggregate_spot_network,
    canonical_state_key,
    population_distance_between_observations,
    population_from_observation,
)


MATRIX_SCHEMA = "alice.obn_observation_distances.v1"
MATRIX_DIRECTORY = "obn_distances"
THRESHOLD_RULES = ("show_all_init", "estimate_init")
MATRIX_FLUSH_ROWS = 25


def observation_distance_matrix(
    analysis_dir: Path,
    observations: list[SpotObservation],
    *,
    flavor: str,
    distance_id: str,
    population_distance: str,
    ground_distance: str,
    coordinate_range: float,
    sinkhorn_regularization: float,
    sinkhorn_iterations: int,
    require_existing: bool = False,
) -> tuple[np.ndarray, str]:
    """Return all pairwise distances, resuming missing rows if interrupted.

    File names contain a content fingerprint. A changed trace or distance
    configuration creates a different artifact rather than overwriting one.
    The float64 NPY can be memory-mapped and reused without recomputation.
    """
    if not observations:
        raise ValueError("A distance matrix requires observations.")
    if not all(value and all(character.isalnum() or character in "-_" for character in value)
               for value in (flavor, distance_id)):
        raise ValueError("Unsafe OBN distance artifact identifier.")
    configuration: JsonDict = {
        "flavor": flavor,
        "distance_id": distance_id,
        "population_distance": population_distance,
        "ground_distance": ground_distance,
        "coordinate_range": coordinate_range,
        "sinkhorn_regularization": sinkhorn_regularization,
        "sinkhorn_iterations": sinkhorn_iterations,
    }
    signature = {
        "configuration": configuration,
        "observations": [
            [item.observation_id, item.iteration, item.metadata.get("population", item.state)]
            for item in observations
        ],
    }
    fingerprint = hashlib.sha256(
        json.dumps(to_jsonable(signature), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    directory = analysis_dir / MATRIX_DIRECTORY
    if not require_existing:
        directory.mkdir(parents=True, exist_ok=True)
    stem = f"{flavor}__{distance_id}__{fingerprint[:16]}"
    # Reuse exact historical whole-population matrices whose signatures used
    # flattened states. This changes no distances and preserves resumability.
    if not (directory / f"{stem}.json").exists():
        legacy_signature = {**signature, "observations": [
            [identifier, iteration, np.asarray(population).reshape(-1).tolist()]
            for identifier, iteration, population in signature["observations"]
        ]}
        legacy_fingerprint = hashlib.sha256(json.dumps(
            to_jsonable(legacy_signature), sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        legacy_stem = f"{flavor}__{distance_id}__{legacy_fingerprint[:16]}"
        if (directory / f"{legacy_stem}.json").exists():
            fingerprint, stem = legacy_fingerprint, legacy_stem
    matrix_path = directory / f"{stem}.npy"
    metadata_path = directory / f"{stem}.json"
    if require_existing and (not metadata_path.is_file() or not matrix_path.is_file()):
        raise FileNotFoundError(f"Required saved observation-distance matrix is missing: {stem}")
    count = len(observations)
    expected_metadata = {
        "schema": MATRIX_SCHEMA,
        "status": "incomplete",
        "fingerprint": fingerprint,
        "configuration": configuration,
        "observation_ids": [item.observation_id for item in observations],
        "matrix": matrix_path.name,
        "shape": [count, count],
        "dtype": "float64",
    }
    if metadata_path.exists():
        metadata = read_json(metadata_path)
        if require_existing and metadata.get("status") != "complete":
            raise ValueError(f"Required saved distance matrix is incomplete: {stem}")
        if (
            metadata.get("schema") != MATRIX_SCHEMA
            or metadata.get("fingerprint") != fingerprint
            or metadata.get("configuration") != configuration
            or metadata.get("observation_ids") != [item.observation_id for item in observations]
        ):
            raise ValueError(f"Saved distance artifact does not match the observations: {stem}")
        if not matrix_path.exists():
            if metadata.get("status") == "complete":
                raise ValueError(f"Completed distance matrix is missing: {stem}")
            matrix = np.lib.format.open_memmap(
                matrix_path, mode="w+", dtype=np.float64, shape=(count, count)
            )
            matrix[:] = np.nan
            np.fill_diagonal(matrix, 0.0)
            matrix.flush()
        else:
            matrix = np.load(matrix_path, mmap_mode="r" if require_existing else "r+")
        if matrix.shape != (count, count) or matrix.dtype != np.float64:
            raise ValueError(f"Saved distance matrix has the wrong shape or type: {stem}")
    else:
        metadata = expected_metadata
        if matrix_path.exists():
            matrix = np.load(matrix_path, mmap_mode="r+")
            if matrix.shape != (count, count) or matrix.dtype != np.float64:
                raise ValueError(f"Saved distance matrix has the wrong shape or type: {stem}")
        else:
            matrix = np.lib.format.open_memmap(
                matrix_path, mode="w+", dtype=np.float64, shape=(count, count)
            )
            matrix[:] = np.nan
            np.fill_diagonal(matrix, 0.0)
            matrix.flush()
        write_json(metadata_path, metadata)
    # A completed artifact needs only a compiled NumPy integrity check, not
    # another Python pass over every pair. The same check also recovers an
    # interrupted artifact whose last data flush preceded its metadata update.
    if not np.all(np.isfinite(matrix)):
        if require_existing:
            raise ValueError(f"Required saved distance matrix contains missing distances: {stem}")
        prepared_populations = {
            item.observation_id: np.ascontiguousarray(
                population_from_observation(item), dtype=np.float64
            )
            for item in observations
        }
        try:
            for left in range(count):
                for right in range(left):
                    forward = float(matrix[left, right])
                    reverse = float(matrix[right, left])
                    if math.isfinite(forward) and math.isfinite(reverse):
                        if forward != reverse:
                            raise ValueError(f"Saved distance matrix is asymmetric: {stem}")
                        continue
                    if math.isfinite(forward) or math.isfinite(reverse):
                        distance = forward if math.isfinite(forward) else reverse
                    else:
                        distance = population_distance_between_observations(
                            observations[left], observations[right],
                            population_distance=population_distance,
                            ground_distance=ground_distance,
                            coordinate_range=coordinate_range,
                            sinkhorn_regularization=sinkhorn_regularization,
                            sinkhorn_iterations=sinkhorn_iterations,
                            prepared_populations=prepared_populations,
                        )
                    if not math.isfinite(distance) or distance < 0:
                        raise ValueError("Set distance must be finite and non-negative.")
                    matrix[left, right] = matrix[right, left] = distance
                if (left + 1) % MATRIX_FLUSH_ROWS == 0:
                    matrix.flush()
        finally:
            # Retain partial progress even if a distance calculation fails.
            matrix.flush()
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0) or not np.array_equal(
        matrix, matrix.T
    ):
        raise ValueError(f"Saved distance matrix is incomplete or invalid: {stem}")
    if metadata["status"] != "complete":
        metadata["status"] = "complete"
        write_json(metadata_path, metadata)
    return matrix, f"{MATRIX_DIRECTORY}/{metadata_path.name}"


def scaled_initial_thresholds(thresholds: dict, multipliers) -> dict:
    """Scale the exact estimate_init value; apply no additional rounding."""
    output = {}
    base = thresholds["estimate_init"]
    for multiplier in multipliers:
        value = float(multiplier)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Threshold factors must be positive finite numbers.")
        label = format(value, ".12g")
        rule = "estimate_init_x" + label.replace(".", "p").replace("-", "m").replace("+", "")
        if rule in output:
            raise ValueError("Duplicate or indistinguishable threshold factors.")
        output[rule] = {**base, "base_rule": "estimate_init", "base_value": float(base["value"]),
                        "factor": value, "value": value * float(base["value"]),
                        "rule": "factor times mean initial-pair distance divided by initial-observation count"}
    if not output:
        raise ValueError("At least one threshold factor is required.")
    return output


def initial_thresholds(
    matrix: np.ndarray,
    initial_indexes: list[int],
    *,
    step: float = 0.001,
) -> dict[str, JsonDict]:
    """Calibrate two thresholds from designated entry observations."""
    if len(set(initial_indexes)) != len(initial_indexes):
        raise ValueError("Initial observation indexes must be distinct.")
    if any(index < 0 or index >= len(matrix) for index in initial_indexes):
        raise ValueError("Initial observation index is out of bounds.")
    if step <= 0:
        raise ValueError("Threshold step must be positive.")
    pairs = [
        float(matrix[left, right])
        for offset, left in enumerate(initial_indexes)
        for right in initial_indexes[offset + 1:]
    ]
    if any(not math.isfinite(value) or value < 0 for value in pairs):
        raise ValueError("Initial-observation distances must be finite and non-negative.")
    minimum = min(pairs) if pairs else 0.0
    average = sum(pairs) / len(pairs) if pairs else 0.0
    below_minimum = math.nextafter(minimum, 0.0) if minimum > 0 else 0.0
    show_all = max(0.0, math.floor(below_minimum / step) * step)
    estimate = average / len(initial_indexes) if len(initial_indexes) >= 2 else 0.0
    common = {"initial_observations": len(initial_indexes), "initial_pairs": len(pairs)}
    return {
        "show_all_init": {
            **common, "value": show_all, "minimum_initial_distance": minimum,
            "rule": "largest 0.001 step strictly below the minimum initial-pair distance",
        },
        "estimate_init": {
            **common, "value": estimate, "mean_initial_distance": average,
            "rule": "mean initial-pair distance divided by initial-observation count",
        },
    }


def connected_distance_spots(
    observations: list[SpotObservation],
    matrix: np.ndarray,
    threshold: float,
) -> tuple[list[MatchedSpotObservation], list[SpotDefinition], dict[str, str]]:
    """Merge connected components of the undirected distance-≤D graph.

    No trajectory edge is needed. Transitivity is deliberate: A and C may
    belong to one spot through B even when their own distance exceeds D.
    The medoid of each component is its saved representative set.
    """
    count = len(observations)
    if matrix.shape != (count, count) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid full-matrix spot assignment input.")
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0) or not np.allclose(
        matrix, matrix.T, rtol=0, atol=0
    ):
        raise ValueError("A complete symmetric non-negative distance matrix is required.")
    # The lower triangle contains each undirected pair exactly once. Building
    # its sparse adjacency and labeling components runs in compiled code.
    adjacency = csr_array(np.tril(matrix <= threshold, k=-1))
    _, labels = connected_components(adjacency, directed=False)
    grouped: dict[int, list[int]] = {}
    for index in range(count):
        grouped.setdefault(int(labels[index]), []).append(index)
    groups = sorted(grouped.values(), key=lambda indexes: min(
        observations[index].observation_id for index in indexes
    ))
    spot_id_by_observation: dict[str, str] = {}
    representative_observation_ids: dict[str, str] = {}
    spots: list[SpotDefinition] = []
    for number, indexes in enumerate(groups, start=1):
        spot_id = f"spot-{number:06d}"
        submatrix = np.asarray(matrix[np.ix_(indexes, indexes)])
        totals = np.sum(submatrix, axis=1)
        medoid_index = min(
            enumerate(indexes),
            key=lambda item: (float(totals[item[0]]), observations[item[1]].observation_id),
        )[1]
        medoid = observations[medoid_index]
        representative_observation_ids[spot_id] = medoid.observation_id
        spots.append(SpotDefinition(
            spot_id=spot_id,
            representative_state=medoid.state,
            canonical_key=canonical_state_key(medoid.state),
            representative_observation_id=medoid.observation_id,
            observation_count=len(indexes),
            objective_values=[
                float(observations[index].objective_value)
                for index in indexes
                if observations[index].objective_value is not None
            ],
        ))
        for index in indexes:
            spot_id_by_observation[observations[index].observation_id] = spot_id
    matched = [
        MatchedSpotObservation(item, spot_id_by_observation[item.observation_id])
        for item in observations
    ]
    return matched, spots, representative_observation_ids


def internal_entry_indexes(
    observations: list[SpotObservation], member_indexes: list[int],
) -> list[int]:
    """Find true run starts and re-entries from outside a parent spot."""
    members = set(member_indexes)
    by_run: dict[str, list[int]] = {}
    for index, observation in enumerate(observations):
        by_run.setdefault(observation.run_dir, []).append(index)
    entries = []
    for run_indexes in by_run.values():
        ordered = sorted(run_indexes, key=lambda index: observations[index].sequence_index)
        for position, index in enumerate(ordered):
            if index in members and (position == 0 or ordered[position - 1] not in members):
                entries.append(index)
    return sorted(entries)


def internal_spot_network(
    all_observations: list[SpotObservation],
    matched: list[MatchedSpotObservation],
    spots: list[SpotDefinition],
) -> JsonDict:
    """Aggregate only genuinely adjacent internal transitions, retaining boundaries."""
    by_id = {item.observation.observation_id: item for item in matched}
    by_run: dict[str, list[SpotObservation]] = {}
    for observation in all_observations:
        by_run.setdefault(observation.run_dir, []).append(observation)
    policy = ConsecutiveSpotTransitionPolicy()
    transitions = []
    stop_runs: dict[str, set[str]] = {}
    leave_runs: dict[str, set[str]] = {}
    merged_counts = {spot.spot_id: 0 for spot in spots}
    entry_counts = {spot.spot_id: 0 for spot in spots}
    exit_counts = {spot.spot_id: 0 for spot in spots}
    for run_name, run_observations in by_run.items():
        ordered = sorted(run_observations, key=lambda item: item.sequence_index)
        segment: list[MatchedSpotObservation] = []
        for position, observation in enumerate(ordered):
            current = by_id.get(observation.observation_id)
            previous = by_id.get(ordered[position - 1].observation_id) if position else None
            next_item = by_id.get(ordered[position + 1].observation_id) if position + 1 < len(ordered) else None
            if current is None:
                if segment:
                    transitions.extend(policy.extract(segment))
                    segment = []
                continue
            segment.append(current)
            if previous is None:
                entry_counts[current.spot_id] += 1
            elif previous.spot_id == current.spot_id:
                merged_counts[current.spot_id] += 1
            else:
                leave_runs.setdefault(previous.spot_id, set()).add(run_name)
            if next_item is None and position + 1 < len(ordered):
                exit_counts[current.spot_id] += 1
                leave_runs.setdefault(current.spot_id, set()).add(run_name)
            if position + 1 == len(ordered):
                stop_runs.setdefault(current.spot_id, set()).add(run_name)
        if segment:
            transitions.extend(policy.extract(segment))
    network = aggregate_spot_network(spots, matched, transitions)
    for node in network["nodes"]:
        identifier = str(node["id"])
        node["w_merged"] = merged_counts[identifier]
        node["w_leave"] = len(leave_runs.get(identifier, set()))
        node["w_stop"] = len(stop_runs.get(identifier, set()))
        node["boundary_entries"] = entry_counts[identifier]
        node["boundary_exits"] = exit_counts[identifier]
    network["semantics"]["w_leave"] = (
        "Runs with an internal transition to another spot or an exit from the parent spot."
    )
    network["semantics"]["w_stop"] = (
        "Runs whose actual final observation is in this internal spot."
    )
    network["semantics"]["boundary_entries"] = (
        "True run starts or re-entries from outside the parent spot."
    )
    network["semantics"]["boundary_exits"] = (
        "Next observations outside the parent spot."
    )
    return network
