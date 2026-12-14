"""Fixed QUBO instances selected reproducibly from external datasets."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import importlib
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from .base import OptimizationProblem


SATQUBOLIB_TRANSFORMATIONS = (
    "NuessleinNMSAT", "Nuesslein2NMSAT", "ChancellorSAT", "ChoiSAT", "RosenbergSAT",
)


def read_dimacs_3sat(text: str) -> tuple[list[list[int]], int]:
    """Read DIMACS, including comments, wrapped clauses and multiple clauses/line."""
    header = None
    tokens = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("c"):
            continue
        if line.startswith("p"):
            parts = line.split()
            if header is not None or tokens or len(parts) != 4 or parts[:2] != ["p", "cnf"]:
                raise ValueError("Expected one DIMACS 'p cnf variables clauses' header before clauses.")
            try:
                header = tuple(map(int, parts[2:]))
            except ValueError as error:
                raise ValueError("DIMACS header counts must be integers.") from error
            if min(header) <= 0:
                raise ValueError("DIMACS variable and clause counts must be positive.")
        else:
            if header is None:
                raise ValueError("DIMACS clauses must follow a 'p cnf' header.")
            try:
                tokens.extend(map(int, line.split()))
            except ValueError as error:
                raise ValueError("DIMACS clauses must contain integer literals.") from error
    if header is None:
        raise ValueError("Missing DIMACS 'p cnf' header.")
    clauses, clause = [], []
    for literal in tokens:
        if literal:
            if abs(literal) > header[0]:
                raise ValueError("DIMACS literal exceeds the declared variable count.")
            clause.append(literal)
        else:
            if len(clause) != 3 or len({abs(value) for value in clause}) != 3:
                raise ValueError("SATQUBOLIB requires exactly three distinct variables per clause.")
            clauses.append(clause)
            clause = []
    if clause or len(clauses) != header[1]:
        raise ValueError("DIMACS clause count or terminating zero does not match the header.")
    return clauses, header[0]


def convert_3sat_to_qubo(clauses, transformation, *, declared_variables=None):
    """Use the pinned upstream conversion, optionally retaining unused SAT bits.

    The default retains the historical dataset label order exactly. For the
    variable-based encodings, declared_variables reserves all SAT labels before
    assigning one auxiliary label per clause, even when a SAT bit is unused.
    """
    if transformation not in SATQUBOLIB_TRANSFORMATIONS:
        raise ValueError("Unsupported SAT-to-QUBO transformation.")
    try:
        from satqubolib.formula import CNF
        from satqubolib import transformations
    except ImportError as error:
        raise ImportError("SATQUBOLIB encoding requires satqubolib==0.1.0; install Alice's requirements.txt.") from error

    conversion = getattr(transformations, transformation)(CNF(clauses))
    conversion.create_qubo()
    mapping = {label: label for pair in conversion.qubo for label in pair}
    labels = sorted(mapping)
    if declared_variables is not None:
        if (isinstance(declared_variables, bool) or not isinstance(declared_variables, int)
                or declared_variables < max(abs(literal) for clause in clauses for literal in clause)):
            raise ValueError("declared_variables must cover every SAT variable.")
        if transformation not in ("NuessleinNMSAT", "ChancellorSAT"):
            raise ValueError("Explicit unused-variable preservation supports NuessleinNMSAT and ChancellorSAT.")
        ancillas = {label: declared_variables + index + 1
                    for index, label in enumerate(conversion.ancilla_list)}
        mapping = {label: ancillas.get(label, label) for label in mapping}
        labels = list(range(1, declared_variables + len(clauses) + 1))
    indexes = {label: index for index, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)))
    for (a, b), value in conversion.qubo.items():
        matrix[indexes[mapping[a]], indexes[mapping[b]]] += value
    return matrix, labels


@dataclass
class QUBOFromDataset(OptimizationProblem):
    """One fixed matrix from a seeded, filename-sorted permutation of a directory.

    Distinct instance_index values with the same directory, pattern and seed
    select without replacement. Reconstructing an index intentionally reuses its
    matrix, allowing setup reloads, algorithm comparisons and repeated runs.
    No process-global or mutable 'used files' registry is involved.
    """

    variable_type: ClassVar[str] = "binary"
    name: str = "qubo_from_dataset"
    dimension: int | None = None
    lower_bound: float = field(default=0.0, init=False)
    upper_bound: float = field(default=1.0, init=False)
    minimize: bool = field(default=True, init=False)
    directory: str | Path | None = None
    seed: int = 0
    instance_index: int = 0
    encoding: str = "dense_text"
    pattern: str = "*"
    transformation: str = "NuessleinNMSAT"
    qubo_matrix: np.ndarray = field(init=False, repr=False)
    source_file: Path = field(init=False)
    variable_labels: list[int] = field(init=False)
    _files: tuple[Path, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for label, value in (("seed", self.seed), ("instance_index", self.instance_index)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{label} must be a nonnegative integer.")
        if self.dimension is not None and (
            isinstance(self.dimension, (bool, np.bool_))
            or not isinstance(self.dimension, (int, np.integer)) or self.dimension <= 0
        ):
            raise ValueError("dimension must be a positive integer or None to infer it.")
        if self.encoding not in ("dense_text", "satqubolib_cnf"):
            raise ValueError("encoding must be 'dense_text' or 'satqubolib_cnf'.")
        if self.encoding == "satqubolib_cnf" and self.transformation not in SATQUBOLIB_TRANSFORMATIONS:
            raise ValueError(f"transformation must be one of {SATQUBOLIB_TRANSFORMATIONS}.")
        if self.directory is None:
            raise ValueError("directory is required; dataset paths must be supplied at runtime.")
        self.directory = Path(self.directory).expanduser().resolve()
        if not self.directory.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {self.directory}")
        # The dataset is a flat directory; recursive patterns would obscure its identity.
        if not isinstance(self.pattern, str) or not self.pattern or "/" in self.pattern or "\\" in self.pattern:
            raise ValueError("pattern must be a nonempty filename glob, without directories.")
        self._files = tuple(sorted(p for p in self.directory.glob(self.pattern) if p.is_file()))
        if not self._files:
            raise ValueError("Dataset contains no files matching pattern.")
        if self.instance_index >= len(self._files):
            raise ValueError("Dataset exhausted: instance_index must be smaller than the file count.")
        order = np.random.default_rng(self.seed).permutation(len(self._files))
        self.source_file = self._files[int(order[self.instance_index])]
        contents = self.source_file.read_bytes()
        matrix, labels, details = self.load_matrix(contents)
        matrix = np.asarray(matrix, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1] or not np.all(np.isfinite(matrix)):
            raise ValueError("QUBO files must encode a nonempty finite square matrix.")
        if self.dimension is not None and matrix.shape != (self.dimension, self.dimension):
            raise ValueError(f"Expected a {self.dimension} by {self.dimension} QUBO matrix, got {matrix.shape}.")
        self.dimension = matrix.shape[0]
        self.qubo_matrix = matrix
        self.qubo_matrix.setflags(write=False)
        self.variable_labels = labels
        self.metadata = {**self.metadata, **details,
                         "variable_type": self.variable_type,
                         "objective_formula": "x.T @ Q @ x",
                         "matrix_convention": "as_stored_no_symmetrization",
                         "source_filename": self.source_file.name,
                         "source_sha256": hashlib.sha256(contents).hexdigest(),
                         "sampling": "seeded_permutation_without_replacement",
                         "seed": int(self.seed), "instance_index": int(self.instance_index)}

    def load_matrix(self, contents: bytes) -> tuple[np.ndarray, list[int], dict[str, Any]]:
        """Encoding extension point; return a matrix, ordered labels and metadata."""
        if self.encoding == "dense_text":
            from io import StringIO

            matrix = np.loadtxt(StringIO(contents.decode("utf-8")), ndmin=2)
            return matrix, list(range(matrix.shape[0])), {}
        clauses, variables = read_dimacs_3sat(contents.decode("utf-8"))
        matrix, labels = convert_3sat_to_qubo(clauses, self.transformation)
        return matrix, labels, {"transformation": self.transformation,
                                "sat_variable_count": variables, "sat_clause_count": len(clauses)}

    def sample_instances(self, count: int) -> list[QUBOFromDataset]:
        """Return consecutive permutation entries for a line's fixed experiments.

        The batch starts at this object's instance_index. Each returned object
        owns its own matrix; optimizer runs never advance the dataset sampler.
        """
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError("count must be a positive integer.")
        if self.instance_index + count > len(self._files):
            raise ValueError("Dataset exhausted: not enough unused files for this batch.")
        instances = [replace(self, instance_index=index, metadata=dict(self.metadata))
                     for index in range(self.instance_index, self.instance_index + count)]
        if any(instance._files != self._files for instance in instances):
            raise ValueError("Dataset file list changed during sampling.")
        return instances

    def sample_solution(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, 2, size=self.dimension)

    def evaluate(self, solution: Any) -> float:
        candidate = np.asarray(solution)
        if candidate.shape != (self.dimension,) or not np.all(np.isin(candidate, [0, 1])):
            raise ValueError(f"Expected a one-dimensional vector of {self.dimension} binary values.")
        candidate = candidate.astype(float)
        return float(candidate @ self.qubo_matrix @ candidate)

    def to_json(self) -> dict[str, Any]:
        return {**super().to_json(), "variable_type": self.variable_type,
                "directory": str(self.directory), "encoding": self.encoding, "pattern": self.pattern,
                "seed": int(self.seed), "instance_index": int(self.instance_index),
                "dataset_files": [p.name for p in self._files],
                "source_filename": self.source_file.name,
                "source_sha256": self.metadata["source_sha256"],
                "variable_labels": self.variable_labels, "qubo_matrix": self.qubo_matrix.tolist()}


@dataclass
class QUBOFromSATQUBOLIB(QUBOFromDataset):
    """One fixed SATQUBOLIB CNF converted with a selectable upstream method.

    size is the SAT clause count (800, 900 or 1000), not the QUBO dimension.
    repository points to a checkout containing dataset/<flag>/<size>.
    """

    name: str = "qubo_from_satqubolib"
    directory: Path | None = field(default=None, init=False)
    encoding: str = field(default="satqubolib_cnf", init=False)
    pattern: str = field(default="*.cnf", init=False)
    repository: str | Path | None = None
    flag: str = "balanced"
    size: int = 800

    def __post_init__(self) -> None:
        if self.flag not in ("balanced", "no_triangle"):
            raise ValueError("flag must be 'balanced' or 'no_triangle'.")
        if isinstance(self.size, (bool, np.bool_)) or not isinstance(self.size, (int, np.integer)) or self.size not in (800, 900, 1000):
            raise ValueError("size must be 800, 900 or 1000 (SAT clause count).")
        if self.repository is None:
            try:
                package = importlib.import_module("satqubolib")
            except ImportError as error:
                raise ImportError("Supply repository=... pointing to a SATQUBOLIB checkout and install satqubolib==0.1.0.") from error
            self.repository = Path(package.__file__).resolve().parent.parent
        self.repository = Path(self.repository).expanduser().resolve()
        self.directory = self.repository / "dataset" / self.flag / str(self.size)
        if not self.directory.is_dir():
            raise FileNotFoundError("SATQUBOLIB dataset not found. The pip package excludes datasets; supply repository=... pointing to a checkout containing dataset/<flag>/<size>.")
        super().__post_init__()
        if self.metadata["sat_clause_count"] != self.size:
            raise ValueError("CNF clause count does not match the selected SATQUBOLIB size.")
        self.metadata.update({"dataset": "SATQUBOLIB", "flag": self.flag, "size": int(self.size)})

    def to_json(self) -> dict[str, Any]:
        return {**super().to_json(), "repository": str(self.repository),
                "flag": self.flag, "size": int(self.size), "transformation": self.transformation}
