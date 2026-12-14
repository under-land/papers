"""Optional lonkit views and metrics over complete, already sampled graphs.

No sampling is performed here. LON and CMLON use lonkit's public classes;
CLON is a companion extension (lonkit has no standalone CLON API). It applies
the same iterative neutral contraction while retaining worsening transitions.
All tolerance settings come from LONConfig defaults, independently of any
epsilon used to build an input quotient. Objective direction is input data.
"""
from dataclasses import asdict
import copy
import hashlib
from importlib.metadata import version
import warnings

import numpy as np

from .lon_aggregation import canonical_labels, quotient


VIEW_TYPES = [dict(id="lonkit_" + kind, kind="lonkit_" + kind, epsilon=1e-12,
                   label="lonkit-" + kind.upper()) for kind in ("lon", "clon", "cmlon")]


def dependencies():
    try:
        import igraph
        from lonkit import LON, CMLON, LONConfig
    except ImportError as error:
        raise ImportError("Install the optional lonkit package to use LON analysis.") from error
    return igraph, LON, CMLON, LONConfig


def settings(minimize):
    _, _, _, config = dependencies()
    return {"package": "lonkit", "version": version("lonkit"),
            "configuration": asdict(config(minimize=minimize)),
            "sampling": "reused_observations_no_new_search",
            "self_loops": "excluded_from_lonkit_graphs_and_metrics",
            "edge_weights": "walk_count_plus_escape_count",
            "fitness_reference": "best_observed_not_proven_global",
            "clon": "companion_iterative_neutral_contraction_retaining_external_edges"}


def make_lon(scores, edges, *, minimize):
    """Construct from weighted observations without expanding counts into rows.

    Keep all vertices, including isolated optima. Match from_trace_data's loop
    removal and Count weights, but do not invent accepted trajectories or run
    endpoints from independent escape observations.
    """
    ig, LON, _, _ = dependencies()
    scores = np.asarray(scores, dtype=float)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 4)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected nonempty finite fitness values.")
    if (np.any(edges[:, :2] < 0) or np.any(edges[:, :2] >= len(scores))
            or np.any(edges[:, 2:] < 0) or np.any(edges[:, 2:].sum(axis=1) <= 0)):
        raise ValueError("Invalid observed transitions.")
    external = edges[edges[:, 0] != edges[:, 1]]
    graph = ig.Graph(n=len(scores), edges=external[:, :2].tolist(), directed=True)
    graph.vs["name"] = [str(i) for i in range(len(scores))]
    graph.vs["Fitness"] = scores.tolist()
    graph.vs["Count"] = [1] * len(scores)
    graph.es["Count"] = external[:, 2:].sum(axis=1).tolist()
    graph.simplify(multiple=True, loops=True, combine_edges={"Count": "sum"})
    return LON(graph=graph, best_fitness=float(scores.min() if minimize else scores.max()), minimize=minimize)


def _compression(lon, *, monotonic):
    """Track original membership through the documented neutral contractions.

    CMLON's actual graph is obtained separately from lonkit.to_cmlon(); this
    replay is necessary because that API does not expose original membership.
    It is checked against the native graph before exporting a CMLON.
    """
    graph = lon.graph.copy()
    labels = np.arange(graph.vcount())
    if monotonic:
        fits = np.asarray(graph.vs["Fitness"])
        pairs = np.asarray(graph.get_edgelist(), dtype=int).reshape(-1, 2)
        a, b = fits[pairs[:, 0]], fits[pairs[:, 1]]
        equal = np.isclose(a, b, atol=lon.eq_atol, rtol=0)
        better = b < a if lon.minimize else b > a
        graph.delete_edges(np.flatnonzero(~equal & ~better).tolist())
    while graph.ecount():
        fits = np.asarray(graph.vs["Fitness"])
        pairs = np.asarray(graph.get_edgelist(), dtype=int).reshape(-1, 2)
        equal = np.isclose(fits[pairs[:, 0]], fits[pairs[:, 1]], atol=lon.eq_atol, rtol=0)
        if not equal.any():
            break
        groups = np.asarray(graph.subgraph_edges(np.flatnonzero(equal).tolist(),
                                                delete_vertices=False).components(mode="weak").membership)
        labels = groups[labels]
        # igraph contraction preserves group order. Select names using the same
        # best-fitness/first-in-graph-order rule as lonkit.
        order = np.lexsort((np.arange(len(fits)), fits if lon.minimize else -fits, groups))
        reps = order[np.r_[True, np.diff(groups[order]) != 0]]
        names = [graph.vs[int(i)]["name"] for i in reps]
        graph.contract_vertices(groups.tolist(), combine_attrs={
            "Fitness": "min" if lon.minimize else "max", "Count": "sum"})
        graph.vs["name"] = names
        graph.simplify(multiple=True, loops=True, combine_edges={"Count": "sum"})
    if monotonic and graph.ecount():
        fits = np.asarray(graph.vs["Fitness"])
        pairs = np.asarray(graph.get_edgelist(), dtype=int)
        better = (fits[pairs[:, 1]] < fits[pairs[:, 0]] if lon.minimize
                  else fits[pairs[:, 1]] > fits[pairs[:, 0]])
        graph.delete_edges(np.flatnonzero(~better).tolist())
    return canonical_labels(labels), graph


def network_metrics(lon, *, model, source_lon=None):
    """Use lonkit formulas on this exact graph, never an extra compression.

    Missing run-performance data is represented by null, not lonkit's default
    zeros, which would misleadingly suggest measured optimization failures.
    """
    from .lon_metrics import MetricWorkspace
    values = MetricWorkspace(lon).compute(model=model,
        source_count=source_lon.n_vertices if source_lon is not None else None)
    values.update(success=None, deviation=None)
    return {"provider": "lonkit", "version": version("lonkit"), "model": model,
            "eq_atol": lon.eq_atol, "reference_fitness": lon.best_fitness,
            "implementation": "shared_arrays_linear_v1",
            "reference": "best_observed", "scope": "full_graph_without_self_loops",
            "values": values, "notes": [
                "Global means best observed; no proven optimum was supplied.",
                "Funnels are sampled graph sinks, not certified landscape basins.",
                "Success and deviation require accepted-run endpoints; unavailable for these observations.",
                ("Neutrality is the fraction of original nodes contracted." if model == "CMLON"
                 else "Neutrality is the fraction of graph nodes incident to an equal-fitness edge.")]}


def metrics_for_graph(graph, *, minimize, source_lon=None, cache=None, native_lon=None):
    model = "CMLON" if graph["kind"] in {"cmlon", "lonkit_cmlon"} else "LON"
    key = None
    if cache is not None:
        # Only metric-relevant data enter the task-local cache key. Internal
        # loops are excluded by the same policy as make_lon. Node ordering and
        # source size remain part of the key; no graph equivalence is guessed.
        scores = np.asarray(graph["score"], dtype="<f8")
        edges = np.asarray(graph["edges"], dtype=np.int64).reshape(-1, 4)
        edges = edges[edges[:, 0] != edges[:, 1]]
        weights = np.column_stack((edges[:, :2], edges[:, 2:].sum(axis=1))).astype("<i8")
        digest = hashlib.sha256()
        digest.update(scores.tobytes()); digest.update(weights.tobytes())
        reference = (native_lon.best_fitness if native_lon is not None else
                     float(scores.min() if minimize else scores.max()) if len(scores) else None)
        tolerance = native_lon.eq_atol if native_lon is not None else dependencies()[3]().eq_atol
        key = (digest.hexdigest(), len(scores), model, bool(minimize), reference, tolerance,
               source_lon.n_vertices if model == "CMLON" and source_lon is not None else None)
        if key in cache:
            metrics = copy.deepcopy(cache[key])
        else:
            metrics = None
    else:
        metrics = None
    if metrics is None:
        lon = native_lon if native_lon is not None else make_lon(graph["score"], graph["edges"], minimize=minimize)
        metrics = network_metrics(lon, model=model, source_lon=source_lon)
        if cache is not None:
            cache[key] = copy.deepcopy(metrics)
    if graph["kind"] == "clustering":
        metrics["notes"].append("This is an encoding-based cluster quotient; centroid fitness labels are best-member fitness, and centroids need not be local optima. Coarse paths need not be realizable paths through original optima.")
    return metrics


def variants(ids, scores, counters, edges, *, minimize, selected=None, cache=None):
    """Yield full columnar graphs with exact membership and native metrics."""
    source = make_lon(scores, edges, minimize=minimize)
    parameters = settings(minimize)
    _, LON, _, _ = dependencies()
    for kind in ("lon", "clon", "cmlon"):
        if selected is not None and "lonkit_" + kind not in selected:
            continue
        recorded_warnings = []
        if kind == "lon":
            labels, native = np.arange(len(scores)), source.graph
        elif kind == "clon":
            labels, native = _compression(source, monotonic=False)
        else:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                native = source.to_cmlon().graph
            recorded_warnings = [str(warning.message) for warning in caught]
            labels, replay = _compression(source, monotonic=True)
            if (native.vs["name"] != replay.vs["name"] or native.vs["Fitness"] != replay.vs["Fitness"]
                    or _edge_counts(native) != _edge_counts(replay)):
                raise ValueError("Membership replay differs from native lonkit CMLON.")
        graph = quotient(ids, scores, counters, edges, labels, kind="clon",
                         minimize=minimize, epsilon=source.eq_atol)
        compressed = graph["edges"]
        group_count = len(graph["score"])
        # Only native edges are exported. Counts retain the original walk/escape
        # split and probabilities retain all original outgoing observations.
        native_groups = labels[np.asarray(native.vs["name"], dtype=int)]
        allowed = np.asarray([native_groups[e.source] * group_count + native_groups[e.target]
                              for e in native.es], dtype=np.int64)
        keep = np.isin(compressed[:, 0] * group_count + compressed[:, 1], allowed)
        excluded = ~keep & (compressed[:, 0] != compressed[:, 1])
        np.add.at(graph["excluded_count"], compressed[excluded, 0], compressed[excluded, 2:].sum(axis=1))
        graph["edges"] = compressed[keep]
        expected = {(int(native_groups[e.source]), int(native_groups[e.target])):e["Count"] for e in native.es}
        actual = {(int(s), int(t)):int(w + x) for s, t, w, x in graph["edges"]}
        if expected != actual:
            raise ValueError("Exported transitions differ from lonkit graph.")
        graph.update(kind="lonkit_" + kind, lonkit={**parameters, "warnings": recorded_warnings},
                     neutrality="lonkit_default_iterative_neutral_contraction" if kind != "lon" else "none",
                     cmlon_improvement="lonkit_default_monotonic_compression" if kind == "cmlon" else None)
        network = LON(graph=native, best_fitness=source.best_fitness, minimize=minimize)
        graph["landscape_metrics"] = metrics_for_graph(graph, minimize=minimize, source_lon=source,
                                                       cache=cache, native_lon=network)
        yield graph


def _edge_counts(graph):
    return {(e.source, e.target):e["Count"] for e in graph.es}
