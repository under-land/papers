"""Streaming encoding-based clustering and a count-preserving LON quotient.

Each distinct recorded optimum contributes once. Clustering uses its original
binary encoding, not a display embedding, fitness, or transition frequency.
Centroids are exact arithmetic means after final assignment; their fitness
labels describe the best recorded member, not an evaluation of the centroid.
"""
from importlib.metadata import version

import numpy as np

from .lon_aggregation import canonical_labels, quotient


def configuration(config):
    value = config.get("clustering", False)
    if value is False or value is None:
        return None
    if value is True:
        value = {}
    if not isinstance(value, dict) or set(value) - {"max_clusters", "seed", "batch_size", "passes"}:
        raise ValueError("clustering must be true or an object of clustering settings.")
    result = {"max_clusters": 200, "seed": 0, "batch_size": 1024, "passes": 1, **value}
    for name, number in result.items():
        if isinstance(number, bool) or not isinstance(number, int) or number < (0 if name == "seed" else 1):
            raise ValueError(f"Clustering {name} must be an integer {'>= 0' if name == 'seed' else '> 0'}.")
    return result


def view_type(options):
    return dict(id="clustering", kind="clustering", epsilon=0.0,
                max_clusters=options["max_clusters"],
                clustering=dict(options),
                label=f"Clustering-LON · ≤ {options['max_clusters']} clusters")


def dependencies():
    try:
        from sklearn.cluster import MiniBatchKMeans
        from threadpoolctl import threadpool_limits
    except ImportError as error:
        raise ImportError("Install the optional scikit-learn and threadpoolctl packages to use clustering-LON analysis.") from error
    return MiniBatchKMeans, threadpool_limits


def cluster_nodes(ids, batches, *, max_clusters=200, seed=0, batch_size=1024, passes=1):
    """Return complete membership and exact centroids using bounded batches.

    `batches()` must replay (archive_ids, binary_matrix) in the same ID order.
    A seeded uniform priority reservoir initializes MiniBatchKMeans. Its warm
    start is followed by `passes` complete streaming passes and a final pass
    assigning every vertex. Empty centers are dropped. Fixed batching, seed,
    source order, package version and one numerical thread give reproducibility.
    """
    options = configuration({"clustering": dict(max_clusters=max_clusters, seed=seed,
                           batch_size=batch_size, passes=passes)})
    ids = np.asarray(ids)
    if ids.ndim != 1 or not len(ids) or np.any(np.diff(ids) <= 0):
        raise ValueError("Expected nonempty strictly ordered archive IDs.")
    MiniBatchKMeans, threadpool_limits = dependencies()
    count, target = len(ids), min(len(ids), max_clusters)
    dimension = None

    def validated():
        nonlocal dimension
        offset = 0
        for keys, values in batches():
            values = np.asarray(values, dtype=np.float32)
            if (values.ndim != 2 or not len(values) or not values.shape[1]
                    or len(values) != len(keys) or not np.isin(values, [0, 1]).all()
                    or not np.array_equal(ids[offset:offset + len(keys)], keys)):
                raise ValueError("Clustering batches must contain every binary encoding in archive ID order.")
            if dimension is None:
                dimension = values.shape[1]
            if values.shape[1] != dimension:
                raise ValueError("Clustering encoding dimensions differ.")
            yield offset, values
            offset += len(keys)
        if offset != count:
            raise ValueError("Clustering batches omitted recorded optima.")

    model = MiniBatchKMeans(n_clusters=target, random_state=seed, batch_size=batch_size)
    labels = np.empty(count, dtype=np.int64)
    warm_size = min(count, max(batch_size, 3 * target))
    with threadpool_limits(limits=1):
        if count <= max_clusters:
            labels[:] = np.arange(count)
            totals = None
            for offset, values in validated():
                if totals is None:
                    totals = np.zeros((target, dimension), dtype=np.float64)
                totals[offset:offset + len(values)] = values
            sizes = np.ones(target, dtype=np.int64)
            training = "identity_below_cluster_cap"
        else:
            # Uniform initialization over the entire archive avoids using just
            # the early walk discoveries as the initial centers.
            rng = np.random.default_rng(seed)
            reservoir, priorities = None, np.empty(0)
            for _, values in validated():
                pool = values if reservoir is None else np.concatenate((reservoir, values))
                keys = np.concatenate((priorities, rng.random(len(values))))
                keep = np.argsort(keys, kind="stable")[:warm_size]
                reservoir, priorities = pool[keep], keys[keep]
            model.partial_fit(reservoir)
            del reservoir, priorities
            for _ in range(passes):
                for _, values in validated():
                    model.partial_fit(values)
            totals = np.zeros((target, dimension), dtype=np.float64)
            sizes = np.zeros(target, dtype=np.int64)
            for offset, values in validated():
                assigned = model.predict(values)
                labels[offset:offset + len(values)] = assigned
                sizes += np.bincount(assigned, minlength=target)
                for group in np.unique(assigned):
                    totals[group] += values[assigned == group].sum(axis=0, dtype=np.float64)
            training = "uniform_reservoir_warm_start_then_full_streaming_passes"
        # Canonical numbering follows first original member; unused centers are
        # omitted. Training centers remain approximate, exported centroids do not.
        _, first = np.unique(labels, return_index=True)
        used = labels[np.sort(first)]
        centroids = totals[used] / sizes[used, None]
        labels = canonical_labels(labels)
    metadata = {"algorithm": "MiniBatchKMeans", "package": "scikit-learn", "version": version("scikit-learn"),
                **options, "parameters": model.get_params(), "training": training,
                "warm_start_size": 0 if count <= max_clusters else warm_size,
                "original_nodes": count, "clusters": len(centroids), "numerical_threads": 1,
                "input": "original_binary_encodings", "distance": "squared_euclidean",
                "weighting": "one_per_distinct_optimum", "centroids": "exact_unweighted_final_member_means",
                "fitness": "best_recorded_member_not_centroid_evaluation"}
    return labels, centroids, metadata


def clustered_graph(ids, scores, counters, edges, batches, *, minimize, **options):
    labels, centroids, metadata = cluster_nodes(ids, batches, **options)
    graph = quotient(ids, scores, counters, edges, labels, kind="clustering", minimize=minimize)
    # The best-member archive ID is useful for details, but is not the position.
    graph.update(centroids=centroids, clustering=metadata, neutrality="not_used",
                 representative_policy="arithmetic_centroid_with_best_member_fitness")
    external = graph["edges"][:, 0] != graph["edges"][:, 1]
    graph["edges"] = graph["edges"][external]
    return graph


def centroid_mds(centroids):
    """Classical Euclidean MDS of centroid vectors (RMS-normalized distance).

    At most the requested number of representatives enter the layout. This
    preserves fractional coordinates; neither bit rounding nor binary Hamming
    distance is meaningful for these centroids.
    """
    centroids = np.asarray(centroids, dtype=float)
    count, dimension = centroids.shape
    centered = centroids - centroids.mean(axis=0)
    # PCA and Euclidean classical MDS coincide. SVD avoids allocating an n*n
    # distance matrix when a user chooses a much larger cap.
    vectors, singular, _ = np.linalg.svd(centered, full_matrices=False)
    positions = np.zeros((count, 2))
    for axis in range(min(2, len(singular))):
        direction = vectors[:, axis]
        if direction[np.argmax(np.abs(direction))] < 0:
            direction = -direction
        positions[:, axis] = direction * singular[axis] / np.sqrt(dimension)
    energy = singular ** 2
    return positions, {"method": "classical_mds_via_svd", "individual_distance": "euclidean_centroid_rms",
                       "scope": "cluster_centroids", "centroid_count": count,
                       "positive_geometry_retained": float(energy[:2].sum()/energy.sum()) if energy.sum() else 1.0}
