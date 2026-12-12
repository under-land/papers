# DBMOPP domain

DBMOPP is a configurable continuous multi-objective problem family based on
geometric attractor regions. Alice evaluates a candidate in the saved bounded
box, projects selected variable subsets into a two-dimensional latent plane,
and computes objective-specific distances to the stored attractor geometry.

The optimizer and decision-space visualizations use the original bounded
candidate coordinates directly; the two-dimensional internal projection is
part of objective evaluation, not a replacement decision representation.
Generated instance artifacts store bounds, projection masks, attractors,
scales, offsets, constraints, generator settings, and provenance.

Alice's study artifacts originate from the published
[DESDEO DBMOPP implementation](https://github.com/industrial-optimization-group/desdeo-problem),
which is based on the [original DBMOPP generator](https://github.com/fieldsend/DBMOPP_generator).
