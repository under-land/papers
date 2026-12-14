"""Recorded random SAT populations and their label-preserving QUBO lifts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.instance_archive import InstanceArchive
from .qubo_dataset import read_dimacs_3sat


@dataclass(frozen=True)
class SATInitializationBatch:
    formula_keys: tuple[str, ...]
    base_seed: int
    population_size: int
    target_runs: int
    transformations: tuple[str, ...] = ("NuessleinNMSAT", "ChancellorSAT")
    namespace: str = "sat_initializations/v1"

    def __post_init__(self):
        if not self.formula_keys or len(set(self.formula_keys)) != len(self.formula_keys):
            raise ValueError("Formula keys must be nonempty and distinct.")
        for value, minimum in ((self.base_seed, 0), (self.population_size, 1), (self.target_runs, 1)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError("Invalid initialization seed or budget.")
        if (not self.transformations or len(set(self.transformations)) != len(self.transformations)
                or any(t not in ("NuessleinNMSAT", "ChancellorSAT") for t in self.transformations)):
            raise ValueError("Choose distinct supported SAT translations.")

    def instance_key(self, index):
        return f"{self.namespace}/{self.formula_keys[index]}"

    def seed(self, index):
        return self.base_seed + 100 * index

    def to_json(self):
        return {"generator": f"{type(self).__module__}.{type(self).__qualname__}",
                "formula_keys": list(self.formula_keys), "base_seed": self.base_seed,
                "population_size": self.population_size, "target_runs": self.target_runs,
                "transformations": list(self.transformations), "namespace": self.namespace,
                "policy": "shared_fair_SAT_bits_and_shared_fair_auxiliary_bits_by_label",
                "seed_schedule": "SeedSequence([base_seed+100*formula_index, run_index, stream]); PCG64",
                "streams": {"sat": 0, "auxiliary": 1}}

    def prepare(self, archive: InstanceArchive):
        rows = []
        for index, source_key in enumerate(self.formula_keys):
            source = archive.describe(source_key)
            _, variables = read_dimacs_3sat(archive.get_bytes(source_key, "formula.cnf").decode("ascii"))
            shape = (self.target_runs, self.population_size)
            sat = np.empty((*shape, variables), dtype=np.uint8)
            for run in range(self.target_runs):
                rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed(index), run, 0])))
                sat[run] = rng.integers(0, 2, size=(self.population_size, variables), dtype=np.uint8)
            payloads = {"sat.npy": archive.array_bytes(sat)}
            projections = {}
            label_sets = {
                t: source["metadata"]["payload_metadata"][t + ".npy"]["variable_labels"]
                for t in self.transformations}
            auxiliary_labels = sorted(set().union(*map(set, label_sets.values())) - set(range(1, variables+1)))
            auxiliary = np.empty((*shape, len(auxiliary_labels)), dtype=np.uint8)
            for run in range(self.target_runs):
                rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed(index), run, 1])))
                auxiliary[run] = rng.integers(0, 2, size=(self.population_size, len(auxiliary_labels)), dtype=np.uint8)
            for transformation in self.transformations:
                name = transformation + ".npy"
                labels = label_sets[transformation]
                if len(set(labels)) != len(labels) or not set(range(1, variables+1)).issubset(labels):
                    raise ValueError("Translation must retain every declared SAT variable exactly once.")
                # Validate the referenced matrix through the archive, too.
                if archive.get_array(source_key, name).shape != (len(labels), len(labels)):
                    raise ValueError("Translation dimensions disagree with its variable labels.")
                columns = [labels.index(label) for label in range(1, variables+1)]
                lifted = np.empty((*shape, len(labels)), dtype=np.uint8)
                lifted[:, :, columns] = sat
                for column, label in enumerate(labels):
                    if label in auxiliary_labels:
                        lifted[:, :, column] = auxiliary[:, :, auxiliary_labels.index(label)]
                payloads[name] = archive.array_bytes(lifted)
                projections[name] = {"sat_columns": columns, "variable_labels": labels,
                                     "matrix_sha256": source["payloads"][name]["sha256"]}
            metadata = {**self.to_json(), "formula_key": source_key, "formula_index": index,
                        "seed": self.seed(index), "numpy_version": np.__version__,
                        "formula_sha256": source["payloads"]["formula.cnf"]["sha256"],
                        "num_variables": variables, "projections": projections}
            # Identical preparation is idempotent; changed recipes fail rather than overwrite.
            record = archive.put(self.instance_key(index), payloads, metadata=metadata)
            rows.append({"key": self.instance_key(index), "payloads": record["payloads"]})
        return {**self.to_json(), "instances": rows}
