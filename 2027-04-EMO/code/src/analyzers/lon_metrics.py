"""Linear-time implementations of the lonkit 0.9 network metric definitions.

One immutable workspace shares fitness, equality masks, sink classifications,
and incoming strengths. CMLON reachability uses one reverse traversal for the
union of best sinks. Input graphs and optimization parameters are unchanged.
"""
import numpy as np


class MetricWorkspace:
    def __init__(self, lon):
        self.graph = lon.graph
        self.count = lon.n_vertices
        self.edges = lon.n_edges
        self.fitness = np.asarray(lon.vertex_fitness, dtype=float)
        self.best = (np.isclose(self.fitness, lon.best_fitness, atol=lon.eq_atol, rtol=0.0)
                     if lon.best_fitness is not None else np.zeros(self.count, dtype=bool))
        self.sinks = np.asarray(self.graph.degree(mode="out")) == 0
        self.best_sinks = self.sinks & self.best
        self.local_sinks = self.sinks & ~self.best
        self.incoming = (self.graph.strength(mode="in", loops=False, weights=self.graph.es["Count"])
                         if self.edges else [0.0] * self.count)
        # Keep Python's sum/order, matching native igraph strength aggregation.
        self.total_weight = sum(self.incoming)
        self.best_sink_weight = self.weight(self.best_sinks)
        self.local_sink_weight = self.weight(self.local_sinks)
        self.pairs = np.asarray(self.graph.get_edgelist(), dtype=np.int64).reshape(-1, 2)
        self.eq_atol = lon.eq_atol
        self._reachability = None

    def weight(self, mask):
        return sum(self.incoming[int(i)] for i in np.flatnonzero(mask))

    def reachability(self):
        if self._reachability is None:
            sinks = np.flatnonzero(self.best_sinks)
            if not len(sinks):
                self._reachability = 0.0
            else:
                # A temporary super-sink has incoming arcs from all best sinks.
                # One reverse traversal finds exactly their union of ancestors.
                graph = self.graph.copy()
                graph.add_vertices(1)
                graph.add_edges([(int(sink), self.count) for sink in sinks])
                self._reachability = (len(graph.subcomponent(self.count, mode="in")) - 1) / self.count
        return self._reachability

    def compute(self, *, model, source_count=None):
        if model not in {"LON", "CMLON"}:
            raise ValueError("Expected LON or CMLON metric model.")
        if model == "CMLON":
            neutral = round(1.0 - self.count / source_count, 4) if source_count else 0.0
            global_weight = self.best_sink_weight
        else:
            incident = np.zeros(self.count, dtype=bool)
            if self.edges:
                equal = np.isclose(self.fitness[self.pairs[:, 0]], self.fitness[self.pairs[:, 1]],
                                   atol=self.eq_atol, rtol=0.0)
                incident[self.pairs[equal].ravel()] = True
            neutral = round(int(incident.sum()) / self.count, 4) if self.count else 0.0
            global_weight = self.weight(self.best)
        sink_total = self.best_sink_weight + self.local_sink_weight
        result = dict(n_optima=self.count, n_edges=self.edges, n_funnels=int(self.sinks.sum()),
                      n_global_funnels=int(self.best_sinks.sum()), neutral=neutral,
                      global_strength=round(global_weight / self.total_weight, 4) if self.total_weight > 0 else 0.0,
                      sink_strength=round(self.best_sink_weight / sink_total, 4) if sink_total > 0 else 0.0)
        if model == "CMLON":
            result["global_funnel_proportion"] = self.reachability()
        return result
