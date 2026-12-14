# CEC 2009 UF decision domain

The CEC 2009 UF suite contains ten unconstrained multi-objective test problems.
UF1–UF7 have two objectives and UF8–UF10 have three. Every objective is
minimized. The pre-study includes UF1–UF10 at 10 and 30 decision variables;
the main study includes the bi-objective subset UF1–UF7 at both dimensions.
The adapter defaults to 30 variables when no dimension is supplied.

## Domain representation in Alice

The original UF problems use coordinate-specific bounds. For example, UF5 has
the canonical domain `[0, 1] × [-1, 1]^(n-1)`, while UF9 uses
`[0, 1]^2 × [-2, 2]^(n-2)` for configured dimension `n`. Alice exposes
every UF problem to its optimizers on the normalized unit cube `[0, 1]^n`. Before evaluation, each
encoded coordinate `u_i` is mapped back to its canonical value:

`x_i = lower_i + u_i (upper_i - lower_i)`.

This affine map is a bijection: no canonical candidate is removed or added.
It makes a common mutation scale, CMA-ES step size, uniform initial sampling,
and normalized decision-space distances comparable across coordinates. As a
result, coordinates shown or compared in Alice's behavior-network
visualizations are normalized coordinates; objective values are the values of
the corresponding canonical UF candidate after the inverse domain mapping.

## Implementation provenance

Alice does not copy or reimplement the UF objective equations. The adapter
delegates evaluation to [jMetalPy 1.9.0](https://github.com/jMetal/jMetalPy),
whose UF module implements the CEC 2009 suite. The original suite definition is
the [CEC 2009 multi-objective competition technical report](https://web.archive.org/web/20160322045456/http://dces.essex.ac.uk/staff/zhang/moeacompetition09.htm),
and an independent established implementation and bound reference is available
in [Pagmo's CEC 2009 documentation](https://esa.github.io/pagmo2/docs/cpp/problems/cec2009.html).

The selected problem ID, jMetalPy version, canonical lower and upper bounds,
and the unit-cube encoding rule are stored in every serialized Alice problem
configuration.
