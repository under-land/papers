# WFG1–WFG3 domains

WFG problems split their continuous variables into position and distance
parameters and support a configurable number of objectives. Their canonical
coordinate bounds are heterogeneous: coordinate `i` spans `[0,2(i+1)]`.

Alice exposes these canonical heterogeneous bounds directly to optimizers.
Inside objective evaluation, each coordinate is divided by its canonical upper
bound before the WFG transformations are applied. That internal normalization
is part of the benchmark objective, not a change to the optimizer's decision
representation: coordinates in Alice visualizations remain canonical `z`
coordinates. WFG1 has mixed separability and a convex/mixed front, WFG2
introduces non-separability and a disconnected front, and WFG3 has a degenerate
linear front.

See the original [Walking Fish Group toolkit paper](https://doi.org/10.1109/TEVC.2005.861417)
and the [pymoo WFG documentation](https://pymoo.org/problems/many/wfg.html).
