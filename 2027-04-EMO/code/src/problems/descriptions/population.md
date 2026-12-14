# Population wrapper domain

`PopulationProblem` lifts another Alice problem from one candidate to a fixed
population of candidates. Its decision is a collection with the configured
population size, and evaluation aggregates member evaluations according to the
wrapper's recorded rule.

The member problem remains authoritative for coordinate bounds, encoding,
objective direction, and any transformation. A population visualization should
therefore read this description together with the wrapped problem's own domain
artifact. PopulationProblem is an Alice composition utility, not an external
benchmark implementation.
