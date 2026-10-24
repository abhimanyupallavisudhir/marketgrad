from __future__ import annotations

import numpy as np


def shares_to_logits(graph, shares, *, temperature: float = 1.0):
    logits = {}
    for edge_id, share in shares.items():
        logits[edge_id] = temperature * np.log(np.maximum(np.asarray(share, dtype=float), 1e-300))
    return logits


def softmax_logits(logits_by_edge, graph, *, temperature: float = 1.0):
    shares = {edge_id: np.zeros(graph.n_goods, dtype=float) for edge_id in logits_by_edge}
    temp = max(float(temperature), 1e-12)
    for source in graph.nodes:
        out_edges = graph.out_edges(source)
        if not out_edges:
            continue
        for good in range(graph.n_goods):
            active = [edge for edge in out_edges if edge.allowed_goods is None or bool(edge.allowed_goods[good])]
            if not active:
                continue
            values = np.array([logits_by_edge[edge.id][good] / temp for edge in active], dtype=float)
            values = values - np.max(values)
            weights = np.exp(values)
            weights = weights / weights.sum()
            for edge, share in zip(active, weights):
                shares[edge.id][good] = share
    return shares


def softmax_logits_update(
    graph,
    shares,
    gradients,
    logits,
    *,
    learning_rate: float,
    temperature: float = 1.0,
):
    if logits is None:
        logits = shares_to_logits(graph, shares, temperature=temperature)
    new_logits = {edge_id: np.asarray(value, dtype=float).copy() for edge_id, value in logits.items()}
    for source in graph.nodes:
        out_edges = graph.out_edges(source)
        if not out_edges:
            continue
        for good in range(graph.n_goods):
            active = [edge for edge in out_edges if edge.allowed_goods is None or bool(edge.allowed_goods[good])]
            if not active:
                continue
            current = np.array([shares[edge.id][good] for edge in active], dtype=float)
            current = current / current.sum() if current.sum() > 0 else np.full(len(active), 1.0 / len(active))
            grad = np.array([gradients[edge.id][good] for edge in active], dtype=float)
            logit_grad = current * (grad - float(current @ grad))
            for edge, delta in zip(active, logit_grad):
                new_logits[edge.id][good] += learning_rate * delta
    return softmax_logits(new_logits, graph, temperature=temperature), new_logits
