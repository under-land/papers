# Random QUBO

The decision domain is the set of binary strings of length N. The default
objective direction is minimization. Each instance has an N by N matrix Q.
For each pair i < j, Q[i,j] is sampled independently from a Gaussian with
mean zero and standard deviation `weight_std` (default 1). Every diagonal
entry and every entry below the diagonal is exactly zero. The matrix is
generated once with NumPy's `default_rng(seed)`; the default seed is zero.

The objective is `x.T @ Q @ x`, equivalently the sum of `Q[i,j] * x[i] * x[j]`
over pairs i < j. Each interaction is counted once. There is no symmetrization,
factor of two, constant term, linear term, or objective normalization.

The instance serialization includes the full matrix, seed, and Gaussian scale.
Algorithm seeds control candidate sampling separately from the instance seed.
An all-zero string or any string with exactly one active bit has objective zero.
For N = 1, or `weight_std = 0`, every solution has objective zero. The class
does not compute an exact optimum; optimum-related methods return no known value.

Population reports display the actual binary strings and raw objective values.
The standard binary operators in the pymoo GA and PySwarms BinaryPSO wrappers
can be used directly with this problem.
