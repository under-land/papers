# DTLZ2 domain

DTLZ2 is a configurable many-objective minimization problem on `[0,1]^n`.
Alice defaults to three objectives and twelve decision variables. On the Pareto
set, the distance coordinates equal `0.5`, producing the positive orthant of a
unit hypersphere in objective space.

Alice evaluates the canonical unit-cube coordinates directly, without a domain
or objective transformation. Decision-space visualizations therefore use the
same coordinates supplied to DTLZ2.

See the original [DTLZ benchmark paper](https://doi.org/10.1007/1-84628-137-7_6)
and the [pymoo DTLZ documentation](https://pymoo.org/problems/many/dtlz.html).
