# Analytic scalar benchmark domains

Alice includes Sphere, Bohachevsky, H1, Schaffer, Rastrigin, Rosenbrock,
Schwefel, and Griewank problems. Each candidate is a real vector sampled and
bounded coordinate-wise by the limits serialized with the problem. Sphere,
Bohachevsky, Schaffer, Rastrigin, Rosenbrock, Schwefel, and Griewank are
minimized; H1 is maximized. Their known optima and exact dimensions are exposed
by each problem configuration.

Classes prefixed `Normalized` use the same decision domain and same optimizer
coordinates as their unnormalized parent. They divide only the scalar objective
by a fixed positive constant, so rankings and optima are unchanged. Therefore,
decision-space visualization coordinates require no inverse transformation;
only displayed objective magnitudes differ.

The standard functions are described in the
[Virtual Library of Simulation Experiments](https://www.sfu.ca/~ssurjano/optimization.html).
H1 and Alice's normalization constants are implementation-specific and are
defined directly in `src/problems/continuous.py`.
