# Dataset QUBO problems

`QUBOFromDataset` selects one file from a flat, external directory and keeps its
matrix fixed for the lifetime of the problem. Every optimizer run in an
experiment therefore sees the same landscape. Run seeds affect the optimizer,
not the problem selection.

The decision domain is binary, with one variable per matrix row. The objective
is minimization of `x.T @ Q @ x`, including diagonal terms. Matrices are used as
stored: no symmetrization, division by two, normalization, or constant offset is
introduced. A symmetric matrix therefore contributes both off-diagonal entries.
`dense_text` files contain whitespace-separated numeric matrix rows; `#`
comments are accepted. Matrices must be finite, square and nonempty. An optional
`dimension` enforces a particular matrix size. A batch enforces the first
instance's dimension on the remaining instances.

File names are sorted and permuted using NumPy's seeded generator. Distinct
`instance_index` values with the same directory contents, pattern and seed
select distinct files. Reusing an index intentionally reconstructs the same
instance for setup reloads and comparisons between algorithms. Sampling never
wraps around on exhaustion. `sample_instances(count)` selects a consecutive
batch beginning at the receiver's index; it does not mutate a sampler cursor.
Repeated calls intentionally reproduce that batch. No global registry is used.
Uniqueness means distinct files, not necessarily distinct matrix contents.

The file list must remain unchanged for reproducible selection. Saved problem
metadata records the file names, selected file's SHA-256, sampling seed, index,
full matrix and variable labels. Dataset paths are supplied at runtime; no
datasets are bundled with Alice. `load_matrix` is the encoding extension point.

## SATQUBOLIB

`QUBOFromSATQUBOLIB(repository=..., flag="balanced", size=800)` selects from
`dataset/<flag>/<size>` in a supplied checkout. Flags are `balanced` and
`no_triangle`; sizes are 800, 900 and 1000 **SAT clauses**, not QUBO dimensions.
The upstream dataset contains DIMACS CNF files rather than precomputed matrices.
The pinned `satqubolib==0.1.0` dependency supplies conversion code but not datasets.
If no repository is supplied, Alice checks beside the installed package; a pip
installation alone will normally require an explicit checkout path.

`transformation` defaults to `NuessleinNMSAT`. Also supported are
`Nuesslein2NMSAT`, `ChancellorSAT`, `ChoiSAT`, and `RosenbergSAT`, using their
upstream default parameters. DIMACS headers, literal bounds, clause counts and
exactly three distinct variables per clause are validated. Each clause is
ordered by upstream `CNF` before conversion. Upstream sparse QUBO coefficients
are copied once into a matrix with ascending variable labels mapped to
contiguous zero-based coordinates; `variable_labels` records that mapping,
including auxiliary variables. No SAT satisfaction score or constant energy
offset is added. Different transformations can produce different dimensions
and energy scales; these are different optimization problems.

Sources: [SATQUBOLIB datasets and code](https://github.com/ZielinskiSebastian/satqubolib),
[transformation examples](https://github.com/ZielinskiSebastian/satqubolib/blob/main/examples/transformations.py),
[PyPI package](https://pypi.org/project/satqubolib/0.1.0/).
