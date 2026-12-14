# Binary benchmark domains

Binary OneMax, Two Peaks, and NK landscapes search `{0,1}^n`. OneMax maximizes
the number of one bits. Two Peaks maximizes the larger of the zero and one
counts, giving optima at both uniform strings. NK maximizes the mean of seeded
local contribution tables; `k` neighboring bits control each locus's epistatic
interaction and hence landscape ruggedness.

Alice stores and visualizes these decisions as binary vectors. Population
matching uses normalized Hamming distance, so no continuous domain
transformation is applied. NK seeds, neighborhoods, and complete contribution
tables are serialized for reproducibility.

For NK landscapes, see [Kauffman and Weinberger (1989)](https://doi.org/10.1016/S0022-5193(89)80019-0).
