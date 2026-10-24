from __future__ import annotations

import numpy as np


def mirror_ascent_update(
    graph,
    shares,
    gradients,
    *,
    learning_rate: float,
    entropy_regularization: float = 0.0,
    min_share: float = 0.0,
    exploration_mass: float = 0.0,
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
            current = np.array([max(float(shares[edge.id][good]), 0.0) for edge in active], dtype=float)
            if current.sum() <= 0:
                current = np.full(len(active), 1.0 / len(active))
            else:
                current = current / current.sum()
            grad = np.array([float(gradients[edge.id][good]) for edge in active], dtype=float)
            if entropy_regularization:
                grad += entropy_regularization * (-np.log(np.maximum(current, 1e-300)) - 1.0)
            grad = grad - float(current @ grad)
            weights = current * np.exp(np.clip(learning_rate * grad, -60.0, 60.0))
            if exploration_mass:
                weights = (1.0 - exploration_mass) * weights + exploration_mass / len(active)
            if min_share:
                weights = np.maximum(weights, min_share)
            total = weights.sum()
            updated = np.full(len(active), 1.0 / len(active)) if total <= 0 else weights / total
            for edge in out_edges:
                new_shares[edge.id][good] = 0.0
            for edge, value in zip(active, updated):
                new_shares[edge.id][good] = value
    return new_shares
