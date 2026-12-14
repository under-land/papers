"""Deterministic abstractions of a complete sampled local-optima graph.

Neutral components use absolute objective differences <= epsilon (default zero)
and weak connectivity of the observed transition graph. Connectivity is
transitive: a component's total fitness range can exceed epsilon. These sampled
components are not proofs of one-flip plateau connectivity. CMLON uses the same
components and retains external transitions only when the best member fitness
improves by more than epsilon.
Community detection uses sparse MCL on the weighted, undirected CLON projection;
the final quotient retains the original directed observation counts.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

KINDS = ("basic", "clon", "cmlon", "community")


def canonical_labels(labels):
    """Number groups in order of their first original node, independent of labels."""
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    ranks = np.empty(len(first), dtype=np.int64)
    ranks[np.argsort(first)] = np.arange(len(first))
    return ranks[inverse]


def validate_epsilon(epsilon):
    epsilon = float(epsilon)
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("LON epsilon must be finite and nonnegative.")
    return epsilon


def lon_view_types(epsilons=(0.0,)):
    """Stable selectable variants; basic and MCL are computed once.

    The smallest epsilon supplies the baseline CLON, CMLON and MCL input.
    Additional epsilons add CLON/CMLON variants without changing the baseline.
    """
    values = sorted(validate_epsilon(value) for value in epsilons)
    if not values or len(set(values)) != len(values):
        raise ValueError("LON epsilons must be a nonempty list of distinct values.")
    result = [{"id": "basic", "kind": "basic", "epsilon": 0.0, "label": "Basic LON"}]
    for kind in ("clon", "cmlon"):
        for index, epsilon in enumerate(values):
            identifier = kind if index == 0 else f"{kind}_epsilon_{epsilon!r}"
            result.append({"id": identifier, "kind": kind, "epsilon": epsilon,
                           "label": f"{kind.upper()} · ε = {epsilon:g}"})
    result.append({"id": "community", "kind": "community", "epsilon": values[0],
                   "label": f"Community quotient · MCL (ε = {values[0]:g})"})
    return result


def neutral_components(scores, edges, *, epsilon=0.0):
    epsilon = validate_epsilon(epsilon)
    scores = np.asarray(scores, dtype=float)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("LON scores must be nonempty and finite.")
    source, target = edges[:, 0], edges[:, 1]
    with np.errstate(over="ignore"):
        equal = np.abs(scores[source] - scores[target]) <= epsilon
    graph = sparse.coo_matrix((np.ones(int(equal.sum())), (source[equal], target[equal])),
                              shape=(len(scores), len(scores))).tocsr()
    _, labels = connected_components(graph, directed=False)
    return canonical_labels(labels)


def _normalise(matrix):
    totals = np.asarray(matrix.sum(axis=0)).ravel()
    return (matrix @ sparse.diags(np.divide(1., totals, out=np.zeros_like(totals), where=totals > 0))).tocsc()


def _prune(matrix, threshold, maximum):
    matrix = matrix.tocsc()
    data, rows, offsets = [], [], [0]
    for col in range(matrix.shape[1]):
        start, end = matrix.indptr[col:col + 2]
        values, indexes = matrix.data[start:end], matrix.indices[start:end]
        order = np.lexsort((indexes, -values))
        keep = order[values[order] >= threshold][:maximum]
        if not len(keep) and len(order):
            keep = order[:1]
        keep = keep[np.argsort(indexes[keep])]
        data.extend(values[keep]); rows.extend(indexes[keep]); offsets.append(len(data))
    return _normalise(sparse.csc_matrix((data, rows, offsets), shape=matrix.shape))


def markov_communities(count, edges, *, inflation=1.5, max_iterations=60,
                       pruning=1e-4, max_column=32, tolerance=1e-6):
    """Bounded sparse MCL; disclose pruning and convergence in the result.

    Positive self-loops support isolated/unsampled nodes. Pruning is a numerical
    clustering approximation only; no observations are removed from the quotient.
    """
    if inflation <= 1 or max_iterations < 1 or max_column < 1 or not 0 <= pruning < 1:
        raise ValueError("Invalid MCL configuration.")
    source, target = edges[:, 0], edges[:, 1]
    weights = (edges[:, 2] + edges[:, 3]).astype(float)
    graph = sparse.coo_matrix((weights, (target, source)), shape=(count, count)).tocsc()
    graph = graph + graph.T
    graph.setdiag(0); graph.eliminate_zeros()
    graph = _normalise(graph) + sparse.eye(count, format="csc")
    graph = _prune(graph, pruning, max_column)
    converged = False
    for iteration in range(1, max_iterations + 1):
        expanded = (graph @ graph).tocsc()
        expanded.data **= inflation
        expanded = _prune(expanded, pruning, max_column)
        difference = expanded - graph
        delta = float(np.max(np.abs(difference.data))) if difference.nnz else 0.
        graph = expanded
        if delta <= tolerance:
            converged = True
            break
    labels = np.empty(count, dtype=np.int64)
    for col in range(count):
        start, end = graph.indptr[col:col + 2]
        values, indexes = graph.data[start:end], graph.indices[start:end]
        # Converged columns can differ by round-off. Treat differences below
        # the convergence scale as ties rather than splitting a uniform block.
        labels[col] = int(indexes[values >= values.max() - 10 * tolerance].min())
    return canonical_labels(labels), {
        "algorithm": "sparse_mcl", "input": "undirected_count_weighted_clon",
        "inflation": inflation, "expansion": 2, "self_loop": 1.,
        "pruning": pruning, "max_column": max_column, "max_iterations": max_iterations,
        "tolerance": tolerance, "iterations": iteration, "converged": converged,
        "extraction": "dominant_attractor_smallest_id_within_10_times_tolerance"}


def abstraction_labels(scores, edges, *, epsilon=0.0, **mcl_options):
    epsilon = validate_epsilon(epsilon)
    scores = np.asarray(scores, dtype=float)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 4)
    if (np.any(edges[:, :2] < 0) or np.any(edges[:, :2] >= len(scores))
            or np.any(edges[:, 2:] < 0)):
        raise ValueError("Invalid LON edges.")
    neutral = neutral_components(scores, edges, epsilon=epsilon)
    compressed = aggregate_edges(neutral, edges)
    communities, metadata = markov_communities(int(neutral.max()) + 1, compressed, **mcl_options)
    metadata["epsilon"] = epsilon
    return {"basic": np.arange(len(scores)), "clon": neutral, "cmlon": neutral,
            "community": canonical_labels(communities[neutral])}, metadata


def aggregate_edges(labels, edges):
    count = int(labels.max()) + 1
    keys, inverse = np.unique(labels[edges[:, 0]] * count + labels[edges[:, 1]], return_inverse=True)
    counts = np.zeros((len(keys), 2), dtype=np.int64)
    np.add.at(counts, inverse, edges[:, 2:])
    return np.column_stack((keys // count, keys % count, counts)).astype(np.int64)


def quotient(ids, scores, counters, edges, labels, *, kind, minimize=True, epsilon=0.0):
    """Columnar graph with exact member IDs, counts and full-source denominators.

    counters columns: encounters, random-start hits, walk samples, escape samples.
    edges columns: source index, target index, walk count, escape count.
    CMLON excludes worsening transitions and internal neutral edges; probabilities
    still use all observed outgoing counts, rather than conditional renormalisation.
    Its external transitions must improve best-member fitness by > epsilon;
    other external counts (including differences within epsilon) are excluded.
    """
    epsilon = validate_epsilon(epsilon)
    ids, scores = np.asarray(ids), np.asarray(scores, dtype=float)
    labels = canonical_labels(np.asarray(labels))
    count = int(labels.max()) + 1
    totals = np.zeros((count, 4), dtype=np.int64)
    np.add.at(totals, labels, counters)
    sizes = np.bincount(labels, minlength=count)
    means = np.bincount(labels, weights=scores, minlength=count) / sizes
    minimum, maximum = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(minimum, labels, scores); np.maximum.at(maximum, labels, scores)
    order = np.lexsort((ids, scores if minimize else -scores, labels))
    representative = order[np.r_[True, np.diff(labels[order]) != 0]]
    membership = np.argsort(labels, kind="stable")
    offsets = np.r_[0, np.cumsum(sizes)]
    observed = counters[:, 2] + counters[:, 3]
    sampled = np.bincount(labels, weights=(observed > 0).astype(int), minlength=count).astype(int)
    compressed = aggregate_edges(labels, edges)
    source, target = compressed[:, 0], compressed[:, 1]
    internal = np.zeros(count, dtype=np.int64)
    self_edges = source == target
    np.add.at(internal, source[self_edges], compressed[self_edges, 2:].sum(axis=1))
    excluded = np.zeros(count, dtype=np.int64)
    if kind == "cmlon":
        fitness = scores[representative]
        with np.errstate(over="ignore"):
            improvement = fitness[source] - fitness[target] if minimize else fitness[target] - fitness[source]
        improving = improvement > epsilon
        filtered = ~improving & ~self_edges
        np.add.at(excluded, source[filtered], compressed[filtered, 2:].sum(axis=1))
        compressed = compressed[improving & ~self_edges]
    return {
        "kind": kind, "archive_ids": ids[membership], "member_offsets": offsets,
        "member_count": sizes, "representative_id": ids[representative],
        "score": scores[representative], "score_min": minimum, "score_max": maximum,
        "score_mean": means, "counters": totals, "sampled_members": sampled,
        "internal_count": internal, "excluded_count": excluded, "edges": compressed,
        "probability_denominator": "all_observed_outgoing_samples_including_internal_and_filtered",
        "epsilon": epsilon if kind != "basic" else 0.0,
        "neutrality": ("exact_fitness_and_weak_observed_transition_connectivity" if epsilon == 0
                       else "absolute_fitness_difference_le_epsilon_and_weak_observed_transition_connectivity"),
        "cmlon_improvement": "best_member_fitness_improvement_gt_epsilon" if kind == "cmlon" else None,
        "representative_policy": "best_objective_then_smallest_archive_id"}
