# IOH-backed problem domains

`IOHProblem` delegates evaluation, optimization direction, and coordinate-wise
bounds to the selected problem in the [IOHprofiler IOHexperimenter library](https://github.com/IOHprofiler/IOHexperimenter).
Alice supports the discovered real-valued and integer suites, records the
function ID, instance ID, class, dimension, and library name, and recreates the
IOH problem for evaluation.

Alice samples and evaluates the canonical IOH coordinates directly. Integer
problems use inclusive integer bounds; real problems use uniform sampling over
their declared box. No additional domain transformation is performed by the
generic adapter. Any transformations intrinsic to an IOH benchmark instance
remain part of IOH's evaluation and are identified by the saved instance ID.
