"""Source-dataset API and study archive preparation for fixed MaxCut inputs.

Only this API reads a dataset's manifest, subsets, graphs and reference files.
Experiments can instead use MaxCutProblem/QUBOFromMaxCut with InstanceArchive,
so prepared studies do not depend on the original dataset directory.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np

from src.instance_archive import InstanceArchive
from .maxcut import (MAXCUT_TRANSFORMATIONS, MaxCutInstance, MaxCutProblem,
                     conversion_metadata, convert_maxcut_to_qubo, transformation_name)


def nonnegative_integer(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer.")


class MaxCutDataset:
    """Manifest-backed external collection, with stable without-replacement sampling.

    manifest.json is a list of records with id, file, sha256, n and m. Optional
    subset files contain relative graph filenames. Optional solution_file and
    reference_cut describe a feasible assignment, not necessarily an optimum.
    """
    def __init__(self, directory, subset="all"):
        if directory is None:
            raise ValueError("Supply a dataset directory at runtime.")
        if (not isinstance(subset, str) or not subset or subset in (".", "..")
                or "/" in subset or "\\" in subset):
            raise ValueError("subset must be a simple logical name.")
        self.directory = Path(directory).expanduser().resolve()
        self.subset = subset
        raw = self._read("manifest.json")
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        rows = json.loads(raw)
        if not isinstance(rows, list) or not rows:
            raise ValueError("MaxCut dataset manifest must be a nonempty list.")
        identifiers, files = set(), set()
        for row in rows:
            if (not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]
                    or not isinstance(row.get("sha256"), str) or len(row["sha256"]) != 64
                    or any(c not in "0123456789abcdef" for c in row["sha256"])):
                raise ValueError("Invalid MaxCut dataset manifest record.")
            self._path(row["file"])
            for label in ("n", "m"):
                nonnegative_integer(row[label], label)
            if row["n"] < 1:
                raise ValueError("A graph must have at least one declared vertex.")
            if row["id"] in identifiers or row["file"] in files:
                raise ValueError("Duplicate dataset instance ID or graph filename.")
            identifiers.add(row["id"])
            files.add(row["file"])
        if subset == "all":
            selected = rows
            subset_bytes = b"all"
        else:
            subset_bytes = self._read(f"subsets/{subset}.txt")
            names = [line.strip() for line in subset_bytes.decode().splitlines() if line.strip()]
            if len(names) != len(set(names)) or not set(names) <= files:
                raise ValueError("Subset contains duplicate or unknown graph filenames.")
            selected = [row for row in rows if row["file"] in set(names)]
        if not selected:
            raise ValueError("MaxCut dataset subset is empty.")
        self.records = tuple(sorted(selected, key=lambda row: row["id"]))
        self.selection_sha256 = hashlib.sha256(raw + b"\0" + subset_bytes).hexdigest()

    def _path(self, relative):
        if (not isinstance(relative, str) or not relative or "\\" in relative
                or PurePosixPath(relative).is_absolute()
                or any(part in ("", ".", "..") for part in relative.split("/"))):
            raise ValueError("Dataset filenames must be relative paths within the collection.")
        path = self.directory / relative
        if not path.resolve().is_relative_to(self.directory):
            raise ValueError("Dataset filename escapes the collection.")
        return path

    def _read(self, relative):
        return self._path(relative).read_bytes()

    def selected_record(self, seed=0, instance_index=0):
        nonnegative_integer(seed, "seed")
        nonnegative_integer(instance_index, "instance_index")
        if instance_index >= len(self.records):
            raise ValueError("Dataset exhausted; instance_index exceeds the selected subset.")
        order = np.random.default_rng(seed).permutation(len(self.records))
        return dict(self.records[int(order[instance_index])])

    def load(self, record):
        data = self._read(record["file"])
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError("MaxCut source graph checksum mismatch.")
        reference = None
        if record.get("solution_file"):
            text = self._read(record["solution_file"]).decode().strip()
            if any(bit not in "01" for bit in text):
                raise ValueError("Reference assignment must contain only binary digits.")
            reference = tuple(map(int, text))
        return MaxCutInstance(data, dict(record), reference)

    def sample(self, seed=0, instance_index=0):
        instance = self.load(self.selected_record(seed, instance_index))
        instance.metadata.update({"sampling":"seeded_permutation_without_replacement",
                                  "seed":int(seed), "instance_index":int(instance_index),
                                  "subset":self.subset, "dataset_manifest_sha256":self.manifest_sha256,
                                  "selection_sha256":self.selection_sha256,
                                  "numpy_version":np.__version__})
        return instance


@dataclass
class MaxCutFromDataset(MaxCutProblem):
    """One seeded selection, fixed for all runs of an ordinary binary experiment."""
    name: str = "maxcut_from_dataset"
    directory: str | Path | None = None
    subset: str = "all"
    seed: int = 0
    instance_index: int = 0

    def __post_init__(self):
        if self.instance is not None or self.archive is not None:
            raise ValueError("MaxCutFromDataset uses directory; use MaxCutProblem for an instance/archive.")
        self.instance = MaxCutDataset(self.directory, self.subset).sample(self.seed, self.instance_index)
        super().__post_init__()

    def sample_instances(self, count):
        nonnegative_integer(count, "count")
        dataset = MaxCutDataset(self.directory, self.subset)
        if self.instance_index + count > len(dataset.records):
            raise ValueError("Dataset exhausted; requested batch exceeds the selected subset.")
        return [MaxCutProblem(instance=dataset.sample(self.seed, index))
                for index in range(self.instance_index, self.instance_index + count)]


@dataclass(frozen=True)
class MaxCutBatch:
    """Prepare graphs and chosen QUBOs once, for direct and translated runs.

    Declare in Study.instance_generators and call Study.prepare_instances.
    Keys depend only on the logical namespace, sampling seed and index. Existing
    keys with different source selection or conversion policy are rejected.
    """
    directory: str | Path
    count: int
    seed: int = 0
    subset: str = "all"
    start_index: int = 0
    transformations: tuple[str, ...] = MAXCUT_TRANSFORMATIONS
    namespace: str = "maxcut"

    def __post_init__(self):
        for label, value in (("count",self.count), ("seed",self.seed), ("start_index",self.start_index)):
            nonnegative_integer(value, label)
        if self.count < 1:
            raise ValueError("count must be positive.")
        names = tuple(transformation_name(name) for name in self.transformations)
        if len(set(names)) != len(names):
            raise ValueError("Choose distinct transformations.")
        object.__setattr__(self, "transformations", names)
        if (not isinstance(self.namespace, str) or not self.namespace or "\\" in self.namespace
                or any(part in ("", ".", "..") for part in self.namespace.split("/"))
                or PurePosixPath(self.namespace).is_absolute()):
            raise ValueError("namespace must be a logical relative archive key prefix.")

    def instance_key(self, index):
        nonnegative_integer(index, "index")
        if index >= self.count:
            raise IndexError("Batch index exceeds its instance count.")
        return f"{self.namespace}/seed_{self.seed}/instance_{self.start_index + index:04d}"

    def to_json(self):
        return {"generator":"MaxCutBatch", "seed":int(self.seed), "count":int(self.count),
                "start_index":int(self.start_index), "subset":self.subset, "namespace":self.namespace,
                "transformations":list(self.transformations),
                "sampling":"seeded_permutation_without_replacement"}

    def prepare(self, archive: InstanceArchive):
        dataset = MaxCutDataset(self.directory, self.subset)
        if self.start_index + self.count > len(dataset.records):
            raise ValueError("Dataset exhausted; requested batch exceeds the selected subset.")
        rows = []
        for index in range(self.count):
            instance = dataset.sample(self.seed, self.start_index + index)
            key = self.instance_key(index)
            details = {name + ".npy":conversion_metadata(instance, name) for name in self.transformations}
            metadata = {"problem":"maxcut", "sampling":{
                            "seed":int(self.seed), "instance_index":int(self.start_index + index),
                            "subset":self.subset, "namespace":self.namespace,
                            "rule":"seeded_permutation_without_replacement"},
                        "graph_metadata":instance.metadata, "payload_metadata":details}
            if archive.contains(key):
                existing = archive.describe(key)
                if existing["metadata"] != metadata:
                    raise ValueError("Archived MaxCut selection or conversion policy differs; use a new namespace.")
                if archive.get_bytes(key, "graph.mc") != instance.data:
                    raise ValueError("Archived MaxCut source differs from the selected graph.")
                for name in self.transformations:
                    matrix = archive.get_array(key, name + ".npy")
                    expected, _ = convert_maxcut_to_qubo(instance, name)
                    if not np.array_equal(matrix, expected):
                        raise ValueError("Archived MaxCut QUBO differs from its formulation.")
                if instance.reference_solution is not None:
                    expected_reference = ("".join(map(str, instance.reference_solution)) + "\n").encode()
                    if archive.get_bytes(key, "reference.txt") != expected_reference:
                        raise ValueError("Archived MaxCut reference differs from the dataset.")
            else:
                payloads = {"graph.mc":instance.data}
                if instance.reference_solution is not None:
                    payloads["reference.txt"] = ("".join(map(str, instance.reference_solution)) + "\n").encode()
                for name in self.transformations:
                    matrix, _ = convert_maxcut_to_qubo(instance, name)
                    payloads[name + ".npy"] = archive.array_bytes(matrix)
                archive.put(key, payloads, metadata=metadata)
            rows.append({"instance_index":self.start_index + index, "key":key,
                         "source_id":instance.metadata["id"], "source_sha256":instance.sha256,
                         "dimension":instance.num_vertices,
                         "reference_cut":instance.reference_cut,
                         "certified_optimal":instance.certified_optimal})
        return {**self.to_json(), "dataset_manifest_sha256":dataset.manifest_sha256, "instances":rows}
