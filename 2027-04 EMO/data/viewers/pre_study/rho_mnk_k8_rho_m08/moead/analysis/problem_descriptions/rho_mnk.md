# rho-MNK domain

rho-MNK is a multi-objective extension of NK on `{0,1}^n`. Every objective is
maximized. The epistasis parameter `k` controls ruggedness, while `rho` controls
the equicorrelation of objective-specific local contributions. Alice draws
correlated normal values, maps them through the normal CDF, and averages the
selected table entries, giving objective values in `[0,1]`.

The decisions shown by Alice are the canonical binary strings, with normalized
Hamming distance used by binary behavior networks. There is no domain
transformation. Seeds, neighborhoods, and full contribution tables are stored
in serialized configurations.

The construction follows the rho-MNK family introduced by
[Verel et al.](https://doi.org/10.1007/978-3-642-15844-5_7).
