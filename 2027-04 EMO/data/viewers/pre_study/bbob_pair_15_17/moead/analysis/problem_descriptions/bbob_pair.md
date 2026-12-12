# Paired BBOB domain

`BBOBPairProblem` forms a bi-objective minimization problem from two functions
in IOH's [BBOB suite](https://iohprofiler.github.io/IOHexperimenter/). A shared
candidate lies in `[-4,4]^n`. Each objective receives its own recorded signed
permutation and translation before IOH evaluates it, allowing the objectives'
good regions to differ while retaining a common bounded decision vector.

Raw objective gaps above each known BBOB optimum are mapped to `g/(g+s)`, where
`s` is a saved calibration scale. This positive monotone score transformation
preserves objective ordering and Pareto dominance and places scores in `[0,1)`.
Visualized decision coordinates are the shared `[-4,4]^n` candidates, not the
two separately transformed IOH coordinates. All maps, offsets, optima, scales,
function IDs, and instance IDs are serialized.
