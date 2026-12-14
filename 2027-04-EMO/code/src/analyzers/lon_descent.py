"""Strict best-improvement binary hill climbers with random tie breaking."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix


class MaxCutDescent:
    """Maximize weighted cut value; preserve the supplied vertex ordering."""

    def __init__(self, variables, endpoints, weights):
        endpoints = np.asarray(endpoints, dtype=np.int64).reshape(-1, 2)
        weights = np.asarray(weights, dtype=float)
        if (variables < 1 or weights.shape != (len(endpoints),)
                or not np.isfinite(weights).all()
                or np.any(endpoints < 0) or np.any(endpoints >= variables)
                or np.any(endpoints[:, 0] == endpoints[:, 1])):
            raise ValueError("Expected finite weighted edges between distinct valid vertices.")
        self.variables, self.endpoints, self.weights = variables, endpoints, weights
        self.adjacency = coo_matrix((np.tile(weights, 2),
            (endpoints.ravel(order="F"), endpoints[:, ::-1].ravel(order="F"))),
            shape=(variables, variables)).tocsc()

    def __call__(self, start, rng):
        bits = np.asarray(start, dtype=np.int8).copy()
        if bits.shape != (self.variables,) or not np.isin(bits, [0, 1]).all():
            raise ValueError("Expected one binary value per vertex.")
        spins = 1 - 2 * bits
        fields = self.adjacency @ spins
        while True:
            gains = spins * fields
            best = float(gains.max())
            if best <= 1e-10:
                cut = np.sum(self.weights[bits[self.endpoints[:, 0]] != bits[self.endpoints[:, 1]]])
                return bits.tolist(), float(cut)
            vertex = rng.choice(np.flatnonzero(np.abs(gains - best) < 1e-10).tolist())
            begin, end = self.adjacency.indptr[vertex:vertex + 2]
            neighbors = self.adjacency.indices[begin:end]
            fields[neighbors] -= 2 * spins[vertex] * self.adjacency.data[begin:end]
            spins[vertex] *= -1
            bits[vertex] = 1 - bits[vertex]


def onemax_descent(start, rng):
    """Maximize number of ones, consuming the same random tie choices as ascent."""
    bits = list(start)
    if any(bit not in (0, 1) for bit in bits):
        raise ValueError("Expected binary values.")
    zeros = [i for i, bit in enumerate(bits) if not bit]
    while zeros:
        vertex = rng.choice(zeros)
        bits[vertex] = 1
        zeros.remove(vertex)
    return bits, float(len(bits))
