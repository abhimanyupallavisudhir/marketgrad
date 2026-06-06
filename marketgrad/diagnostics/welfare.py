from __future__ import annotations

from marketgrad.algorithms.shares import total_welfare


def welfare_by_node(graph, state):
    out = {}
    for node_id, node in graph.nodes.items():
        out[node_id] = 0.0 if node.utility is None else float(node.utility.value(state.x[node_id], state.y[node_id]))
    return out
