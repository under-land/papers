# ZDT1–ZDT3 domains

ZDT1, ZDT2, and ZDT3 are two-objective minimization problems on the continuous
unit hypercube `[0,1]^n`, with `n=30` by default. The first decision coordinate
controls the first objective; the remaining coordinates form the distance term
whose optimum is reached when they are all zero. ZDT1 has a convex front, ZDT2
a non-convex front, and ZDT3 a disconnected front.

Alice uses the canonical decision coordinates directly: there is no domain or
objective transformation. Consequently, behavior-network distances and plotted
centroids are expressed in the original unit-cube coordinates.

See the original [Zitzler–Deb–Thiele test-suite paper](https://doi.org/10.1162/106365600568202)
and the [pymoo ZDT documentation](https://pymoo.org/problems/multi/zdt.html).
