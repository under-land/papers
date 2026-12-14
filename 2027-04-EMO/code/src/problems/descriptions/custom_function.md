# Custom scalar function domain

The legacy `src.problem.OptimizationProblem` compatibility class evaluates a
caller-supplied scalar Python objective. Its candidate is a continuous vector
sampled within the configured scalar lower and upper bounds, and its configured
`minimize` flag determines the optimization direction.

Alice applies no implicit domain or objective transformation. Any scaling,
clipping, discretization, or other mapping performed inside the supplied
function belongs to that experiment and must be documented by its author. This
class exists primarily to load older Alice run artifacts and is not backed by
an external benchmark library.
