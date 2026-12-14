"""Small, explicit graph summaries for the flat OBN sidebar."""
from __future__ import annotations

import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path, connected_components


def basic_graph_metrics(nodes, edges) -> dict:
    """Unweighted undirected topology; ignore loops and parallel edge copies.

    Paths include only reachable distinct vertex pairs. Centrality is mean
    normalised undirected betweenness, endpoints excluded. Sum of betweenness
    across nodes equals sum(d(s,t)-1) across reachable unordered pairs: each
    shortest path contributes one unit per internal vertex, even when there
    are ties. This gives the exact mean without computing every node's score.
    Normalisation uses all potential pairs, including disconnected pairs.
    """
    indexes = {str(node["id"]): i for i, node in enumerate(nodes)}
    if len(indexes) != len(nodes):
        raise ValueError("Duplicate graph node identifiers.")
    n = len(nodes)
    pairs = set()
    for edge in edges:
        source, target = str(edge["source"]), str(edge["target"])
        if source not in indexes or target not in indexes:
            raise ValueError("Graph edge refers to an unknown node.")
        if source != target:
            pairs.add((indexes[source], indexes[target]))
    rows, columns = zip(*sorted(pairs)) if pairs else ([], [])
    graph = csr_matrix((np.ones(len(pairs), dtype=np.int8), (rows, columns)), shape=(n, n))
    components = int(connected_components(graph, directed=True, connection="weak", return_labels=False)) if n else 0
    total_distance = reachable_pairs = maximum = 0
    # Compiled sparse shortest paths in bounded batches avoid a dense n-by-n
    # allocation, even for large STN views. Exclude zero-length self-pairs.
    for first in range(0, n, 64):
        distances = shortest_path(graph, directed=False, unweighted=True, method="D",
                                  indices=np.arange(first, min(first + 64, n)))
        selected = distances[np.isfinite(distances) & (distances > 0)]
        if selected.size:
            total_distance += int(np.sum(selected))
            reachable_pairs += int(selected.size)
            maximum = max(maximum, int(np.max(selected)))
    return {"schema": "alice.obn_basic_metrics.v1", "n_components": components,
            "average_path_length": total_distance / reachable_pairs if reachable_pairs else None,
            "maximum_path_length": maximum if reachable_pairs else None,
            "mean_betweenness_centrality": (total_distance - reachable_pairs) / (n * (n - 1) * (n - 2)) if n > 2 else 0.,
            "reachable_pairs": reachable_pairs // 2, "nodes": n, "external_edges": len(pairs),
            "definitions": {"components": "weakly connected; isolated roundels included",
                            "paths": "unweighted undirected shortest paths over reachable distinct roundel pairs",
                            "centrality": "mean normalised undirected betweenness; endpoints excluded; all potential other-node pairs used for normalisation; range 0 to 1"}}


def add_basic_metrics(html: str, metrics: dict) -> str:
    """Insert presentation-only metrics without changing the saved graph payload."""
    start, end = "<!-- OBN_BASIC_METRICS_START -->", "<!-- OBN_BASIC_METRICS_END -->"
    if start in html:
        index = html.index(start)
        html = html[:index] + html[html.index(end, index) + len(end):]
    payload = json.dumps(metrics, separators=(",", ":"), allow_nan=False)
    block = r'''<!-- OBN_BASIC_METRICS_START -->
<script>(()=>{const metrics=__BASIC_METRICS__,stats=document.querySelector('aside .stats');if(!stats)return;
const entries=[['n_components','Weak components','Weakly connected components of the complete graph; isolated roundels included.'],['average_path_length','Average path length','Mean unweighted undirected shortest-path length over reachable distinct roundel pairs. Edge directions are ignored; unreachable pairs and self-pairs are excluded. Unit: edges.'],['maximum_path_length','Maximum path length','Largest finite unweighted undirected shortest-path length over reachable distinct roundels. Unit: edges.'],['mean_betweenness_centrality','Mean betweenness','Mean normalised undirected node betweenness centrality, endpoints excluded. Scores use all potential other-roundel pairs; unreachable pairs contribute zero. Range: 0 to 1.']];
for(const [key,label,description] of entries){const cell=document.createElement('div'),value=document.createElement('strong'),caption=document.createElement('span');cell.dataset.metric=key;cell.title=description;value.textContent=metrics[key]===null?'—':Number(metrics[key]).toLocaleString(undefined,Number.isInteger(metrics[key])?{}:{maximumSignificantDigits:5});caption.textContent=label;cell.append(value,caption);stats.append(cell)}
const note=document.createElement('p');note.className='note';note.id='basic-metric-definitions';note.textContent='Paths: reachable undirected pairs, in edges. Centrality: mean normalised betweenness. Hover a metric for its definition. Metrics use the complete graph, including when edges are hidden.';stats.after(note);
})();</script>
<!-- OBN_BASIC_METRICS_END -->'''.replace("__BASIC_METRICS__", payload)
    return html.replace("</body>", block + "\n</body>")
