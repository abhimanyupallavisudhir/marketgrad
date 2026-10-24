from __future__ import annotations

import numpy as np


def project_simplex(values, *, z: float = 1.0):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return v.copy()
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, v.size + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.full(v.size, z / v.size)
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / rho
    return np.maximum(v - theta, 0.0)


def projected_gradient_update(
    graph,
    shares,
    gradients,
    *,
    learning_rate: float,
    min_share: float = 0.0,
):
    new_shares = {edge_id: np.asarray(value, dtype=float).copy() for edge_id, value in shares.items()}
    for source in graph.nodes:
        out_edges = graph.out_edges(source)
        if not out_edges:
            continue
        for good in range(graph.n_goods):
            active = [edge for edge in out_edges if edge.allowed_goods is None or bool(edge.allowed_goods[good])]
            if not active:
                for edge in out_edges:
                    new_shares[edge.id][good] = 0.0
                continue
            values = np.array([shares[edge.id][good] + learning_rate * gradients[edge.id][good] for edge in active], dtype=float)
            projected = project_simplex(values)
            if min_share:
                projected = np.maximum(projected, min_share)
                projected = projected / projected.sum()
            for edge in out_edges:
                new_shares[edge.id][good] = 0.0
            for edge, value in zip(active, projected):
                new_shares[edge.id][good] = value
    return new_shares
