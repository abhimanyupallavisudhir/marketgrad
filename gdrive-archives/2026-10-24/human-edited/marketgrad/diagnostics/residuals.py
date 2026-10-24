from __future__ import annotations

import numpy as np


def constraint_residual_norm(state) -> float:
    values = []
    for key in ("forward_residual_norm", "adjoint_residual_norm"):
        if key in state.diagnostics:
            values.append(float(state.diagnostics[key]))
    return float(np.linalg.norm(values)) if values else 0.0


def flow_residuals(graph, state):
    residuals = {}
    for node in graph.nodes:
        outgoing = graph.goods.zeros()
        for edge in graph.out_edges(node):
            outgoing += state.q[edge.id]
        residuals[node] = state.y[node] - outgoing
    return residuals
