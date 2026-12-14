"""Prepare fixed random 3SAT instances and translations in a study archive."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import subprocess
import sys

import numpy as np

from src.instance_archive import InstanceArchive
from .qubo_dataset import convert_3sat_to_qubo, read_dimacs_3sat


def generate_random_3sat(num_variables: int, num_clauses: int, seed: int):
    """Uniform independent clauses, three distinct variables and fair signs.

    Duplicate clauses are allowed. A child process isolates upstream's global
    NumPy RNG from optimizer and caller random states. No SAT filtering occurs.
    """
    for name, value, minimum in (("num_variables", num_variables, 3),
                                 ("num_clauses", num_clauses, 1), ("seed", seed, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if seed >= 2**32:
        raise ValueError("seed must be smaller than 2**32 for the upstream NumPy generator.")
    program = """import json,sys,numpy as np
from satqubolib.generators import RandomSAT
n,m,seed=json.load(sys.stdin)
np.random.seed(seed)
print(json.dumps(RandomSAT(num_vars=n,num_clauses=m).generate().clauses))
"""
    result = subprocess.run([sys.executable, "-B", "-c", program],
                            input=json.dumps([num_variables, num_clauses, seed]),
                            text=True, capture_output=True, check=True)
    clauses = json.loads(result.stdout)
    dimacs = f"p cnf {num_variables} {num_clauses}\n" + "".join(
        " ".join(map(str, clause)) + " 0\n" for clause in clauses)
    parsed, declared = read_dimacs_3sat(dimacs)
    if declared != num_variables or len(parsed) != num_clauses:
        raise ValueError("Generator returned different variable or clause counts.")
    return dimacs.encode("ascii")


@dataclass(frozen=True)
class Random3SATBatch:
    num_variables: int
    num_clauses: int
    seeds: tuple[int, ...]
    transformations: tuple[str, ...] = ("NuessleinNMSAT", "ChancellorSAT")
    namespace: str = "random_3sat"

    def __post_init__(self):
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Formula seeds must be nonempty and distinct.")
        if (not self.transformations or len(set(self.transformations)) != len(self.transformations)
                or any(name not in ("NuessleinNMSAT", "ChancellorSAT") for name in self.transformations)):
            raise ValueError("Choose distinct NuessleinNMSAT and/or ChancellorSAT translations.")
        for value, minimum in ((self.num_variables, 3), (self.num_clauses, 1)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError("Invalid random 3SAT variable or clause count.")
        if any(isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32 for seed in self.seeds):
            raise ValueError("Formula seeds must be uint32-compatible integers.")

    def instance_key(self, index: int) -> str:
        if not 0 <= index < len(self.seeds):
            raise IndexError("Formula instance index is out of range.")
        return f"{self.namespace}/n{self.num_variables}_m{self.num_clauses}/seed_{self.seeds[index]}"

    def to_json(self):
        return {"generator": "satqubolib.generators.RandomSAT", "num_variables": self.num_variables,
                "num_clauses": self.num_clauses, "seeds": list(self.seeds),
                "transformations": list(self.transformations), "namespace": self.namespace,
                "sampling": "uniform_clauses_with_replacement", "satisfiability_filter": "none"}

    def prepare(self, archive: InstanceArchive):
        rows, hashes = [], set()
        for index, seed in enumerate(self.seeds):
            key = self.instance_key(index)
            if not archive.contains(key):
                formula = generate_random_3sat(self.num_variables, self.num_clauses, seed)
                clauses, _ = read_dimacs_3sat(formula.decode())
                payloads = {"formula.cnf": formula}
                payload_metadata = {}
                for transformation in self.transformations:
                    matrix, labels = convert_3sat_to_qubo(clauses, transformation,
                                                        declared_variables=self.num_variables)
                    filename = transformation + ".npy"
                    payloads[filename] = archive.array_bytes(matrix)
                    payload_metadata[filename] = {"transformation": transformation,
                                                  "variable_labels": labels, "dimension": len(labels)}
                archive.put(key, payloads, metadata={
                    "generator": "satqubolib.generators.RandomSAT", "generator_version": version("satqubolib"),
                    "numpy_version": np.__version__, "num_variables": self.num_variables,
                    "num_clauses": self.num_clauses, "seed": seed,
                    "sampling": "uniform_clauses_with_replacement", "satisfiability_filter": "none",
                    "source_sha256": hashlib.sha256(formula).hexdigest(),
                    "payload_metadata": payload_metadata})
            record = archive.describe(key)
            metadata = record["metadata"]
            if (metadata["num_variables"], metadata["num_clauses"], metadata["seed"]) != (
                    self.num_variables, self.num_clauses, seed):
                raise ValueError("Archived formula parameters do not match the requested batch.")
            if (metadata.get("generator") != "satqubolib.generators.RandomSAT"
                    or metadata.get("sampling") != "uniform_clauses_with_replacement"
                    or metadata.get("satisfiability_filter") != "none"):
                raise ValueError("Archived formula generation policy does not match.")
            formula = archive.get_bytes(key, "formula.cnf")
            fingerprint = hashlib.sha256(formula).hexdigest()
            if fingerprint != metadata["source_sha256"] or fingerprint in hashes:
                raise ValueError("Duplicate formula or inconsistent source checksum in batch.")
            hashes.add(fingerprint)
            clauses, variables = read_dimacs_3sat(formula.decode())
            if variables != self.num_variables or len(clauses) != self.num_clauses:
                raise ValueError("Archived formula has different dimensions.")
            for transformation in self.transformations:
                matrix = archive.get_array(key, transformation + ".npy")
                dimension = self.num_variables + self.num_clauses
                if matrix.shape != (dimension, dimension) or not np.isfinite(matrix).all():
                    raise ValueError("Invalid archived translation dimensions or coefficients.")
            rows.append({"instance_index": index, "key": key, "source_sha256": fingerprint})
            print(f"Prepared instance {index + 1}/{len(self.seeds)}: {key}", file=sys.stderr, flush=True)
        return {**self.to_json(), "instances": rows}
