"""Fixed weighted MaxCut graphs and exact binary QUBO formulations.

Dataset and archive locations are supplied by callers. No graph is resampled
when an optimizer starts another run; all n vertex bits, including isolates,
remain in the binary search space.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import ClassVar

import numpy as np

from src.instance_archive import InstanceArchive
from .base import OptimizationProblem


MAXCUT_TRANSFORMATIONS = ("mqlib", "dimod")
MAXCUT_CONVERSION_RULE = "maxcut_binary_formulas_v1"


def transformation_name(name):
    if not isinstance(name, str) or name.lower() not in MAXCUT_TRANSFORMATIONS:
        raise ValueError("transformation must be 'mqlib' or 'dimod'.")
    return name.lower()


def binary_candidate(solution, dimension):
    candidate = np.asarray(solution)
    if candidate.shape != (dimension,) or not np.isin(candidate, (0, 1)).all():
        raise ValueError("Expected one binary value per graph vertex.")
    return candidate.astype(np.int8)


@dataclass
class MaxCutInstance:
    """Validated n/m weighted edge-list bytes and an optional feasible reference.

    Input vertex labels are 1..n; internal indexes and search vectors are 0..n-1.
    Reference status never implies optimality unless the parity upper bound is
    independently attained. A feasible reference is not returned as best_result.
    """
    data: bytes = field(repr=False)
    metadata: dict = field(default_factory=dict)
    reference_solution: tuple[int, ...] | None = field(default=None, repr=False)
    num_vertices: int = field(init=False)
    endpoints: np.ndarray = field(init=False, repr=False)
    weights: np.ndarray = field(init=False, repr=False)
    reference_cut: float | None = field(init=False, default=None)
    certified_optimal: bool = field(init=False, default=False)

    def __post_init__(self):
        if not isinstance(self.data, bytes):
            raise TypeError("MaxCut graph data must be bytes.")
        lines = (line.strip() for line in self.data.decode("utf8").splitlines())
        lines = iter(line for line in lines if line and not line.startswith(("#", "%", "c ")))
        try:
            header = next(lines).split()
            if len(header) != 2:
                raise ValueError
            n, m = map(int, header)
            if n < 1 or not 0 <= m <= n * (n - 1) // 2:
                raise ValueError
        except (StopIteration, ValueError) as error:
            raise ValueError("Expected an 'n m' header for a nonempty simple undirected graph.") from error
        endpoints, weights, seen = [], [], set()
        for line in lines:
            fields = line.split()
            if len(fields) != 3:
                raise ValueError("Expected one 'u v weight' record per edge.")
            u, v = sorted((int(fields[0]) - 1, int(fields[1]) - 1))
            weight = float(fields[2])
            if not 0 <= u < v < n or not math.isfinite(weight) or (u, v) in seen:
                raise ValueError("Invalid endpoint, self-loop, duplicate edge or non-finite weight.")
            seen.add((u, v))
            endpoints.append((u, v))
            weights.append(weight)
            if len(weights) > m:
                raise ValueError("Graph edge count differs from its header.")
        if len(weights) != m:
            raise ValueError("Graph edge count differs from its header.")
        self.num_vertices = n
        self.endpoints = np.asarray(endpoints, dtype=np.int64).reshape((-1, 2))
        self.weights = np.asarray(weights, dtype=float)
        self.endpoints.setflags(write=False)
        self.weights.setflags(write=False)
        self.metadata = dict(self.metadata)
        if "sha256" in self.metadata and self.metadata["sha256"] != self.sha256:
            raise ValueError("Graph source checksum differs from its metadata.")
        for key, actual in (("n", n), ("m", m)):
            if key in self.metadata and self.metadata[key] != actual:
                raise ValueError("Graph dimensions disagree with dataset metadata.")
        if self.reference_solution is not None:
            bits = binary_candidate(self.reference_solution, n)
            self.reference_solution = tuple(map(int, bits))
            self.reference_cut = self.cut_value(bits)
            claimed = self.metadata.get("reference_cut")
            if claimed not in (None, "") and not math.isclose(
                    self.reference_cut, float(claimed), rel_tol=1e-10, abs_tol=1e-8):
                raise ValueError("Reference assignment does not attain its reported cut value.")
            if self.metadata.get("reference_status") == "certified_optimal_parity":
                crosses = bits[self.endpoints[:, 0]] != bits[self.endpoints[:, 1]]
                if not np.all(crosses[self.weights > 0]) or np.any(crosses[self.weights < 0]):
                    raise ValueError("Reference assignment fails its claimed parity certificate.")
                self.certified_optimal = True
        elif self.metadata.get("reference_status") == "certified_optimal_parity":
            raise ValueError("A parity certificate requires its assignment.")

    @property
    def sha256(self):
        return hashlib.sha256(self.data).hexdigest()

    def cut_value(self, solution):
        bits = binary_candidate(solution, self.num_vertices)
        crosses = bits[self.endpoints[:, 0]] != bits[self.endpoints[:, 1]]
        return float(np.sum(self.weights[crosses]))


def convert_maxcut_to_qubo(instance: MaxCutInstance, transformation="mqlib"):
    """Return (upper-triangular Q, offset), with E=x.T@Q@x+offset.

    Native algebraic implementations of the reference formulations, not bindings:
    mqlib negates its maximization QUBO, giving E=-cut.
    dimod matches ising_to_qubo(h=0,J=edge_weights), giving E=sum(w)-2*cut.
    No third-party conversion package, ancillas or symmetry reduction is used.
    """
    name = transformation_name(transformation)
    scale = 1.0 if name == "mqlib" else 2.0
    matrix = np.zeros((instance.num_vertices, instance.num_vertices))
    u, v = instance.endpoints.T
    degree = np.zeros(instance.num_vertices)
    np.add.at(degree, u, instance.weights)
    np.add.at(degree, v, instance.weights)
    np.fill_diagonal(matrix, -scale * degree)
    matrix[u, v] = 2 * scale * instance.weights
    offset = 0.0 if name == "mqlib" else float(np.sum(instance.weights))
    if not np.isfinite(matrix).all() or not math.isfinite(offset):
        raise ValueError("MaxCut-to-QUBO coefficients overflowed.")
    return matrix, offset


def conversion_metadata(instance, transformation):
    name = transformation_name(transformation)
    return {"transformation":name, "conversion_rule":MAXCUT_CONVERSION_RULE,
            "implementation":"native_reference_formula", "dimension":instance.num_vertices,
            "variable_labels":list(range(1, instance.num_vertices + 1)),
            "matrix_convention":"upper_triangular", "auxiliary_variables":0,
            "cut_scale":1.0 if name == "mqlib" else 2.0,
            "energy_offset":0.0 if name == "mqlib" else float(np.sum(instance.weights)),
            "source_sha256":instance.sha256}


@dataclass
class MaxCutProblem(OptimizationProblem):
    """Maximize a fixed graph's cut over n unconstrained binary vertex labels.

    Provide either an instance or (archive, instance_key). Archive loading never
    reads the source dataset, samples a graph or creates missing payloads.
    """
    variable_type: ClassVar[str] = "binary"
    name: str = "maxcut"
    dimension: int | None = None
    lower_bound: float = field(default=0.0, init=False)
    upper_bound: float = field(default=1.0, init=False)
    minimize: bool = field(default=False, init=False)
    instance: MaxCutInstance | None = field(default=None, repr=False)
    archive: InstanceArchive | None = field(default=None, repr=False)
    instance_key: str = ""

    def __post_init__(self):
        if (self.instance is None) == (self.archive is None):
            raise ValueError("Supply either a MaxCutInstance or an archive and instance_key.")
        if self.archive is not None:
            record = self.archive.describe(self.instance_key)
            if record["metadata"].get("problem") != "maxcut":
                raise ValueError("Archive entry is not a MaxCut instance.")
            reference = None
            if "reference.txt" in record["payloads"]:
                text = self.archive.get_bytes(self.instance_key, "reference.txt").decode().strip()
                if any(bit not in "01" for bit in text):
                    raise ValueError("Invalid reference assignment.")
                reference = tuple(map(int, text))
            self.instance = MaxCutInstance(self.archive.get_bytes(self.instance_key, "graph.mc"),
                                          record["metadata"]["graph_metadata"], reference)
        if not isinstance(self.instance, MaxCutInstance):
            raise TypeError("instance must be a MaxCutInstance.")
        if self.dimension is not None and (isinstance(self.dimension, (bool, np.bool_))
                or not isinstance(self.dimension, (int, np.integer))
                or self.dimension != self.instance.num_vertices):
            raise ValueError("MaxCut dimension differs from the declared number of vertices.")
        self.dimension = self.instance.num_vertices
        self.variable_labels = list(range(1, self.dimension + 1))
        self.metadata = {**self.metadata, **self.instance.metadata,
                         "variable_type":"binary", "source_sha256":self.instance.sha256,
                         "objective_formula":"sum of crossing edge weights, each edge once",
                         "reference_cut":self.instance.reference_cut,
                         "certified_optimal":self.instance.certified_optimal}

    def sample_solution(self, rng):
        return rng.integers(0, 2, size=self.dimension)

    def evaluate(self, solution):
        return self.instance.cut_value(solution)

    def best_solution(self):
        return list(self.instance.reference_solution) if self.instance.certified_optimal else None

    def best_result(self):
        return self.instance.reference_cut if self.instance.certified_optimal else None

    def to_json(self):
        data = {**super().to_json(), "instance_key":self.instance_key,
                "variable_labels":self.variable_labels}
        if self.archive is None:
            data["graph"] = self.instance.data.decode("utf8")
            if self.instance.reference_solution is not None:
                data["reference_solution"] = list(self.instance.reference_solution)
        return data


@dataclass
class QUBOFromMaxCut(MaxCutProblem):
    """Minimize a selected exact QUBO of the same n-bit MaxCut instance."""
    name: str = "qubo_from_maxcut"
    minimize: bool = field(default=True, init=False)
    transformation: str = "mqlib"
    qubo_matrix: np.ndarray = field(init=False, repr=False)
    energy_offset: float = field(init=False)

    def __post_init__(self):
        self.transformation = transformation_name(self.transformation)
        super().__post_init__()
        expected = conversion_metadata(self.instance, self.transformation)
        if self.archive is None:
            matrix, offset = convert_maxcut_to_qubo(self.instance, self.transformation)
        else:
            payload = self.transformation + ".npy"
            record = self.archive.describe(self.instance_key)
            if record["metadata"].get("payload_metadata", {}).get(payload) != expected:
                raise ValueError("Archived MaxCut translation metadata differs from the requested formulation.")
            matrix = self.archive.get_array(self.instance_key, payload)
            offset = expected["energy_offset"]
            if (matrix.shape != (self.dimension, self.dimension) or not np.isfinite(matrix).all()
                    or np.any(np.tril(matrix, -1))):
                raise ValueError("Invalid archived upper-triangular MaxCut QUBO.")
            self.metadata["matrix_sha256"] = record["payloads"][payload]["sha256"]
        matrix.setflags(write=False)
        self.qubo_matrix, self.energy_offset = matrix, offset
        self.metadata.update({**expected, "objective_formula":"x.T @ Q @ x + energy_offset"})

    def evaluate(self, solution):
        bits = binary_candidate(solution, self.dimension).astype(float)
        return float(bits @ self.qubo_matrix @ bits + self.energy_offset)

    def cut_value_from_energy(self, energy):
        return (self.energy_offset - float(energy)) / self.metadata["cut_scale"]

    def best_result(self):
        if self.instance.certified_optimal:
            return self.energy_offset - self.metadata["cut_scale"] * self.instance.reference_cut
        return None

    def to_json(self):
        data = {**super().to_json(), "transformation":self.transformation,
                "energy_offset":self.energy_offset}
        if self.archive is None:
            data["qubo_matrix"] = self.qubo_matrix.tolist()
        return data
