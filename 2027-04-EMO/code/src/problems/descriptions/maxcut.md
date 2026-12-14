# Fixed MaxCut instances and QUBOs

`MaxCutProblem` maximizes the sum of weights crossing a partition of a fixed
simple undirected graph. Its search space is `{0,1}^n`, with one bit per vertex,
`variable_type="binary"`, bounds zero and one, and `minimize=False`. Isolates
remain variables. Signed and fractional finite weights are supported. There is
no balance constraint, auxiliary variable, rescaling or vertex fixing.

`MaxCutInstance(data=...)` validates UTF-8 edge-list bytes: an `n m` header and
exactly m `u v weight` records, with labels 1..n. Blank lines and comments
starting with `#`, `%` or `c ` are ignored. Duplicate undirected edges,
self-loops, invalid endpoints and nonfinite weights are rejected. Search vector
index i refers to input vertex i+1. For a graph supplied programmatically:

```python
from src.problems import MaxCutInstance, MaxCutProblem, QUBOFromMaxCut

graph = MaxCutInstance(b"4 3\n1 2 1\n2 3 -2\n1 3 0.5\n")
direct = MaxCutProblem(instance=graph)
qubo = QUBOFromMaxCut(instance=graph, transformation="mqlib")
```

## Dataset sampling API

`MaxCutDataset(directory, subset="all")` reads an external collection. Its
`manifest.json` is a nonempty list of records containing `id`, `file`, `sha256`,
`n` and `m`. Optional `subsets/<name>.txt` files list relative graph filenames.
Optional `solution_file`, `reference_cut` and `reference_status` describe a
reference assignment, stored as n binary characters. Other provenance fields
are preserved. Paths must remain inside the supplied dataset directory.

`MaxCutFromDataset(directory=..., seed=0, instance_index=0, subset="all")`
provides an ordinary problem directly from that API. Manifest IDs are sorted,
then permuted with an isolated NumPy seeded generator. Distinct indices sample
without replacement; setup reloads reproduce the same selection. Exhaustion is
an error, not wraparound. `sample_instances(count)` returns consecutive fixed
problems beginning at the configured index. Dataset order in the manifest does
not affect sorting. Keep the manifest/subset unchanged; their checksums, the
graph checksum, seed, index and NumPy version record the selection identity.

Reference assignments are reevaluated on the actual graph. A feasible reference
is a lower bound, not a known optimum. `best_result()`/`best_solution()` return
values only when `reference_status="certified_optimal_parity"` is checked by
verifying every positive edge crosses and every negative edge stays within a
side, attaining the sum-of-positive-weights upper bound. Other reference cuts
remain in metadata, without a claim of optimality.

## Shared study preparation

Use `MaxCutBatch` in `Study.instance_generators`, analogous to `Random3SATBatch`:

```python
from src.problems import MaxCutBatch
from src.study import Study

batch = MaxCutBatch(directory=dataset_directory, count=10, seed=17,
                    subset="all", transformations=("mqlib", "dimod"))
study = Study(instance_generators=[batch])
# Invoke study.prepare_instances(archive) separately, or src.prepare_instances.
```

Preparation selects once and stores source `graph.mc`, an optional checked
`reference.txt`, and each selected `<transformation>.npy` in one immutable
InstanceArchive entry. An empty transformations tuple prepares direct inputs
only. Metadata records sampling, source provenance, conversion policy, offsets
and variable labels; the archive supplies creation timestamps and checksums.
Existing identical inputs are validated and reused; conflicting policies are
rejected. Experiment code always accesses prepared data through InstanceArchive:

```python
from src.instance_archive import InstanceArchive
from src.problems import MaxCutProblem, QUBOFromMaxCut

archive = InstanceArchive.for_study(study_directory)
key = batch.instance_key(0)
direct = MaxCutProblem(archive=archive, instance_key=key)
qubo = QUBOFromMaxCut(archive=archive, instance_key=key, transformation="dimod")
```

These share the same graph and vertex ordering. Both can be used in ordinary
OptimizationExperiment/ExperimentLine configurations with any optimizer that
supports Alice's binary problem interface. Run seeds affect search, not graph
selection. The source dataset is unnecessary on execution machines after
preparation. Archive loading never samples or translates missing inputs.
For a standalone sampled problem, pass `sampled.instance` into QUBOFromMaxCut.

## Exact translation conventions

Both choices use native NumPy implementations of the reference formulas, not
bindings to MQLib or DIMOD; neither package is required. They produce an n by n
upper-triangular Q, retain all n bits, and minimize `x.T @ Q @ x + energy_offset`.

* `mqlib`: negate MQLib's maximization QUBO. Diagonal entries are negative
  weighted degrees; each edge contributes `2*w` off diagonal. Offset is zero
  and energy is exactly `-cut`.
* `dimod`: match `ising_to_qubo(h=0, J=edge_weights)` under `s=2*x-1`.
  Diagonal entries are negative twice the weighted degrees, edge entries are
  `4*w`, and offset is `sum(w)`. Energy is `sum(w)-2*cut`.

`cut_value_from_energy` recovers the original cut value. The two choices have
the same minimizers; their scales/offsets differ, not their graph encodings.
Stored `.npy` files contain Q only; read `energy_offset` from payload metadata
when consuming them with a generic QUBO reader. The specialized class applies
the offset and retains reference-optimum semantics correctly.

Sources: [MQLib conversion](https://github.com/MQLib/MQLib/blob/master/src/problem/qubo_instance.cpp),
[DIMOD conversion](https://docs.dwavequantum.com/en/latest/ocean/api_ref_dimod/generated/dimod.utilities.ising_to_qubo.html).
